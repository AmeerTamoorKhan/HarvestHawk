/* CerealFieldSim — daily crop process model (phenology, water, N, protection, stress, yield)
 * Thermal-time (BBCH) phenology with vernalisation/photoperiod for winter types,
 * FAO-56 single-Kc soil-water bucket, N nutrition index vs. a crop demand curve,
 * foliar disease / FHB / BYDV / weeds / lodging / heat sub-models.
 * Pure JS, no deps. Exposes CropSim (window) and module.exports (node).
 */
(function (root) {
  'use strict';

  // ---------- RNG ----------
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { let u = 0, v = 0; while (u === 0) u = r(); v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const lerp = (a, b, t) => a + (b - a) * t;
  const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

  // ---------- Climates (monthly normals) ----------
  const CLIMATES = {
    dk_taastrup: { name: 'Denmark — Taastrup (55.7°N)', lat: 55.67,
      T: [1.5, 1.6, 3.8, 7.8, 11.9, 15.2, 17.8, 17.6, 14.2, 9.8, 5.8, 2.8],
      P: [50, 38, 38, 33, 45, 58, 65, 75, 60, 70, 62, 58],
      ETo: [0.2, 0.4, 1.0, 2.0, 3.2, 3.8, 3.7, 3.0, 1.8, 0.8, 0.3, 0.2],
      DTR: [4, 5, 7, 9, 10, 10, 10, 9, 8, 6, 4, 4], wetP: [0.55, 0.48, 0.45, 0.38, 0.38, 0.4, 0.42, 0.45, 0.45, 0.52, 0.56, 0.58], wind: 4.5 },
    se_alnarp: { name: 'Sweden — Alnarp/Skåne (55.7°N)', lat: 55.66,
      T: [0.5, 0.5, 2.8, 7.0, 11.5, 15.0, 17.5, 17.0, 13.5, 9.0, 5.0, 2.0],
      P: [48, 35, 40, 35, 45, 60, 70, 72, 60, 65, 62, 55],
      ETo: [0.2, 0.4, 0.9, 1.9, 3.1, 3.7, 3.6, 2.9, 1.7, 0.7, 0.3, 0.2],
      DTR: [4, 5, 7, 9, 10, 10, 10, 9, 8, 6, 4, 4], wetP: [0.55, 0.48, 0.45, 0.38, 0.38, 0.4, 0.42, 0.45, 0.47, 0.52, 0.56, 0.58], wind: 5.0 },
    se_uppsala: { name: 'Sweden — Uppsala (59.9°N)', lat: 59.86,
      T: [-3.0, -3.2, 0.0, 5.3, 10.8, 15.0, 17.6, 16.3, 11.6, 6.4, 2.0, -1.5],
      P: [40, 30, 30, 32, 40, 60, 70, 70, 55, 55, 50, 45],
      ETo: [0.1, 0.3, 0.8, 1.8, 3.0, 3.7, 3.6, 2.7, 1.5, 0.6, 0.2, 0.1],
      DTR: [4, 5, 7, 9, 10, 10, 10, 9, 8, 6, 4, 4], wetP: [0.5, 0.45, 0.42, 0.38, 0.38, 0.42, 0.45, 0.47, 0.47, 0.5, 0.52, 0.52], wind: 3.8 },
    de_central: { name: 'Central Germany (51.5°N)', lat: 51.5,
      T: [0.8, 1.5, 4.8, 8.8, 13.2, 16.3, 18.3, 17.9, 14.0, 9.6, 4.9, 1.8],
      P: [50, 42, 48, 45, 62, 70, 80, 70, 55, 50, 55, 58],
      ETo: [0.3, 0.6, 1.3, 2.4, 3.4, 3.9, 4.0, 3.3, 2.0, 1.0, 0.4, 0.2],
      DTR: [5, 6, 8, 10, 11, 11, 11, 11, 10, 8, 5, 4], wetP: [0.5, 0.45, 0.45, 0.42, 0.45, 0.45, 0.45, 0.42, 0.4, 0.42, 0.5, 0.52], wind: 3.5 },
    pannonian: { name: 'Pannonian / continental (47°N)', lat: 47.0,
      T: [-0.5, 1.5, 6.5, 12.0, 17.0, 20.5, 22.5, 22.0, 17.0, 11.5, 5.5, 1.0],
      P: [30, 30, 32, 45, 60, 70, 55, 50, 45, 40, 48, 40],
      ETo: [0.4, 0.8, 1.8, 3.0, 4.2, 5.0, 5.5, 4.7, 3.0, 1.6, 0.6, 0.3],
      DTR: [7, 8, 10, 12, 12, 12, 13, 13, 12, 10, 7, 6], wetP: [0.35, 0.33, 0.33, 0.35, 0.38, 0.38, 0.3, 0.28, 0.28, 0.3, 0.38, 0.38], wind: 3.0 }
  };

  // ---------- Crops ----------
  // stages: [BBCH, cumulative development units from sowing]; units = degree-days (Tb 0 °C),
  // multiplied by vernalisation/photoperiod factors between BBCH 20 and 50.
  const CROPS = {
    winter_wheat: { name: 'Winter wheat', cls: 'wheat', winter: true, sow: [9, 20],
      stages: [[0, 0], [10, 150], [13, 330], [21, 450], [25, 560], [30, 760], [31, 820], [32, 880], [37, 990], [39, 1050], [45, 1130], [51, 1190], [55, 1250], [59, 1300], [61, 1340], [65, 1390], [69, 1440], [71, 1500], [75, 1640], [77, 1730], [83, 1860], [85, 1950], [87, 2040], [89, 2180], [92, 2280]],
      Hpot: 0.88, Ntot: 250, tillPot: 3.5, tillSurv: 0.6, seedRate: 300, gpsPot: 42, tgwPot: 47, rowSp: 0.125,
      spike: { len: 0.085, w: 0.013, th: 0.011, n: 18, awn: 0.0, awnSpread: 0.15, nod: 0.25, density: 1.0 },
      leaf: { len: 0.25, w: 0.019, n: 8 }, stemR: 0.0022,
      col: { leaf: [81, 112, 78], glauc: 0.35, head: [140, 164, 126], ripe: [204, 176, 110], stemRipe: [214, 196, 140] },
      fhbSus: 1.0, lodgeRes: 1.0, frostKill: -22 },
    spring_wheat: { name: 'Spring wheat', cls: 'wheat', winter: false, sow: [4, 1],
      stages: [[0, 0], [10, 140], [13, 290], [21, 380], [25, 470], [30, 600], [31, 650], [32, 700], [37, 790], [39, 840], [45, 900], [51, 950], [55, 1000], [59, 1040], [61, 1070], [65, 1110], [69, 1160], [71, 1210], [75, 1340], [77, 1420], [83, 1530], [85, 1610], [87, 1690], [89, 1800], [92, 1880]],
      Hpot: 0.82, Ntot: 200, tillPot: 2.4, tillSurv: 0.7, seedRate: 450, gpsPot: 36, tgwPot: 42, rowSp: 0.125,
      spike: { len: 0.08, w: 0.012, th: 0.010, n: 16, awn: 0.0, awnSpread: 0.15, nod: 0.2, density: 1.0 },
      leaf: { len: 0.23, w: 0.018, n: 7 }, stemR: 0.002,
      col: { leaf: [85, 117, 83], glauc: 0.3, head: [142, 166, 128], ripe: [206, 178, 112], stemRipe: [214, 196, 140] },
      fhbSus: 1.0, lodgeRes: 1.0, frostKill: -6 },
    winter_barley: { name: 'Winter barley (6-row)', cls: 'barley', winter: true, sow: [9, 12],
      stages: [[0, 0], [10, 140], [13, 310], [21, 420], [25, 530], [30, 700], [31, 750], [32, 800], [37, 890], [39, 940], [45, 1000], [49, 1040], [51, 1070], [55, 1110], [59, 1150], [61, 1180], [65, 1220], [69, 1260], [71, 1300], [75, 1420], [77, 1490], [83, 1600], [85, 1680], [87, 1760], [89, 1880], [92, 1960]],
      Hpot: 0.95, Ntot: 200, tillPot: 4.0, tillSurv: 0.55, seedRate: 280, gpsPot: 42, tgwPot: 46, rowSp: 0.125,
      spike: { len: 0.07, w: 0.018, th: 0.016, n: 16, awn: 0.12, awnSpread: 0.35, nod: 1.0, density: 1.0, sixRow: true },
      leaf: { len: 0.2, w: 0.014, n: 8 }, stemR: 0.0021,
      col: { leaf: [102, 127, 63], glauc: 0.1, head: [138, 156, 86], ripe: [214, 190, 118], stemRipe: [220, 204, 146] },
      fhbSus: 0.6, lodgeRes: 0.75, frostKill: -14 },
    spring_barley: { name: 'Spring barley (2-row)', cls: 'barley', winter: false, sow: [4, 1],
      stages: [[0, 0], [10, 130], [13, 270], [21, 350], [25, 430], [30, 540], [31, 580], [32, 620], [37, 700], [39, 740], [45, 790], [49, 820], [51, 850], [55, 880], [59, 910], [61, 940], [65, 980], [69, 1020], [71, 1060], [75, 1170], [77, 1240], [83, 1340], [85, 1420], [87, 1490], [89, 1590], [92, 1660]],
      Hpot: 0.78, Ntot: 140, tillPot: 3.6, tillSurv: 0.72, seedRate: 340, gpsPot: 22, tgwPot: 50, rowSp: 0.125,
      spike: { len: 0.075, w: 0.010, th: 0.009, n: 22, awn: 0.12, awnSpread: 0.18, nod: 1.0, density: 1.0 },
      leaf: { len: 0.18, w: 0.013, n: 7 }, stemR: 0.0019,
      col: { leaf: [100, 124, 61], glauc: 0.08, head: [140, 158, 88], ripe: [216, 192, 120], stemRipe: [222, 206, 150] },
      fhbSus: 0.6, lodgeRes: 0.8, frostKill: -5 },
    winter_rye: { name: 'Winter rye (hybrid)', cls: 'rye', winter: true, sow: [9, 15],
      stages: [[0, 0], [10, 140], [13, 300], [21, 400], [25, 500], [30, 680], [31, 730], [32, 780], [37, 870], [39, 910], [45, 970], [51, 1010], [55, 1060], [59, 1110], [61, 1160], [65, 1220], [69, 1280], [71, 1340], [75, 1480], [77, 1570], [83, 1700], [85, 1800], [87, 1890], [89, 2020], [92, 2120]],
      Hpot: 1.45, Ntot: 185, tillPot: 4.5, tillSurv: 0.5, seedRate: 200, gpsPot: 52, tgwPot: 38, rowSp: 0.125,
      spike: { len: 0.11, w: 0.010, th: 0.009, n: 26, awn: 0.03, awnSpread: 0.25, nod: 0.6, density: 1.0 },
      leaf: { len: 0.26, w: 0.014, n: 7 }, stemR: 0.0023,
      col: { leaf: [105, 127, 88], glauc: 0.55, head: [150, 166, 132], ripe: [196, 172, 112], stemRipe: [208, 190, 138] },
      fhbSus: 0.35, lodgeRes: 0.7, frostKill: -25 },
    winter_triticale: { name: 'Winter triticale', cls: 'triticale', winter: true, sow: [9, 18],
      stages: [[0, 0], [10, 150], [13, 320], [21, 430], [25, 540], [30, 740], [31, 800], [32, 860], [37, 960], [39, 1020], [45, 1100], [51, 1160], [55, 1220], [59, 1270], [61, 1310], [65, 1370], [69, 1420], [71, 1480], [75, 1620], [77, 1710], [83, 1840], [85, 1930], [87, 2020], [89, 2160], [92, 2260]],
      Hpot: 1.15, Ntot: 215, tillPot: 3.3, tillSurv: 0.58, seedRate: 280, gpsPot: 50, tgwPot: 46, rowSp: 0.125,
      spike: { len: 0.115, w: 0.017, th: 0.014, n: 22, awn: 0.05, awnSpread: 0.22, nod: 0.45, density: 1.0 },
      leaf: { len: 0.28, w: 0.022, n: 8 }, stemR: 0.0027,
      col: { leaf: [95, 120, 88], glauc: 0.6, head: [156, 172, 140], ripe: [200, 174, 112], stemRipe: [212, 194, 140] },
      fhbSus: 0.9, lodgeRes: 0.8, frostKill: -20 }
  };

  const BBCH_TEXT = [
    [0, 'Germination'], [10, 'First leaf through coleoptile'], [11, 'First leaf unfolded'], [12, '2 leaves unfolded'], [13, '3 leaves unfolded'],
    [21, 'Tillering — first tiller'], [23, 'Tillering — 3 tillers'], [25, 'Tillering — 5 tillers'], [29, 'End of tillering'],
    [30, 'Stem elongation begins (pseudostem erect)'], [31, 'First node detectable'], [32, 'Second node'], [37, 'Flag leaf just visible'], [39, 'Flag leaf ligule visible'],
    [41, 'Booting — flag leaf sheath extending'], [45, 'Boot swollen'], [49, 'First awns visible'],
    [51, 'Heading begins — tip of ear visible'], [55, 'Half of ear emerged'], [59, 'Ear fully emerged'],
    [61, 'Anthesis begins'], [65, 'Full flowering'], [69, 'End of flowering'],
    [71, 'Watery ripe'], [75, 'Medium milk'], [77, 'Late milk'], [83, 'Early dough'], [85, 'Soft dough'], [87, 'Hard dough'], [89, 'Fully ripe'], [92, 'Over-ripe / harvest']
  ];
  function bbchText(b) { let t = BBCH_TEXT[0][1]; for (const [k, s] of BBCH_TEXT) if (b >= k) t = s; return t; }

  const SOILS = { sand: { name: 'Sandy', taw: 85, colour: [112, 94, 74] }, loam: { name: 'Sandy loam / loam', taw: 155, colour: [82, 66, 54] }, clay: { name: 'Clay loam', taw: 180, colour: [74, 64, 56] } };

  const DEFAULTS = {
    crop: 'winter_wheat', climate: 'dk_taastrup', year: 2026, seed: 7, sowDOYshift: 0,
    seedRate: null, variety: { height: 1.0, resistance: 0.5, lodging: 0.5, earliness: 0 },
    tempOffset: 0, rainFactor: 1, windMean: null, cloudBias: 0,
    heatwave: { on: false, start: '06-10', days: 6, dT: 8 },
    drought: { on: false, start: '05-01', end: '06-10' },
    storm: { on: false, date: '07-05', gust: 22, rain: 25 },
    soil: 'loam', initMoist: 0.15,
    irrigation: { mode: 'none', trigger: 0.55, amount: 25, from: 30, to: 85 },
    N: { soil: 45, sowing: 0, tiller: 50, gs31: 90, flag: 40 },
    fung: { t0: false, t1: true, t2: true, t3: false },
    herb: { autumn: true, spring: false }, weedSeedbank: 120,
    insecticide: false, pgr: { gs31: true, gs37: false }
  };

  function deepMerge(a, b) { const o = Array.isArray(a) ? a.slice() : Object.assign({}, a); for (const k in b) { if (b[k] && typeof b[k] === 'object' && !Array.isArray(b[k]) && a && typeof a[k] === 'object') o[k] = deepMerge(a[k], b[k]); else if (b[k] !== undefined) o[k] = b[k]; } return o; }
  function doyOf(y, m, d) { return Math.round((Date.UTC(y, m - 1, d) - Date.UTC(y, 0, 1)) / 864e5) + 1; }
  function mdToDOY(y, md) { const [m, d] = md.split('-').map(Number); return doyOf(y, m, d); }
  function dayLength(lat, doy) {
    const decl = 23.44 * Math.PI / 180 * Math.sin(2 * Math.PI * (284 + doy) / 365);
    const phi = lat * Math.PI / 180; const x = clamp(-Math.tan(phi) * Math.tan(decl), -1, 1);
    return 24 / Math.PI * Math.acos(x);
  }
  function monthlyInterp(arr, doy) { // smooth interpolation through mid-month values
    const mpos = (doy - 15.2) / 30.44; const i0 = Math.floor(mpos); const f = mpos - i0;
    const a = arr[((i0 % 12) + 12) % 12], b = arr[(((i0 + 1) % 12) + 12) % 12];
    return a + (b - a) * (0.5 - 0.5 * Math.cos(Math.PI * f));
  }
  function stageToBBCH(stages, u) {
    if (u <= 0) return 0;
    for (let i = 1; i < stages.length; i++) if (u < stages[i][1]) { const [b0, u0] = stages[i - 1], [b1, u1] = stages[i]; return b0 + (b1 - b0) * (u - u0) / (u1 - u0); }
    return stages[stages.length - 1][0];
  }
  function nDemandFrac(b) { // cumulative fraction of total crop N demand by BBCH
    const pts = [[0, 0], [13, 0.04], [21, 0.1], [29, 0.2], [31, 0.3], [39, 0.68], [59, 0.95], [75, 1.0], [99, 1.0]];
    for (let i = 1; i < pts.length; i++) if (b < pts[i][0]) { const [x0, y0] = pts[i - 1], [x1, y1] = pts[i]; return y0 + (y1 - y0) * (b - x0) / (x1 - x0); }
    return 1;
  }
  function kcOf(b) { if (b < 20) return 0.4; if (b < 39) return lerp(0.4, 1.15, (b - 20) / 19); if (b < 75) return 1.15; if (b < 92) return lerp(1.15, 0.25, (b - 75) / 17); return 0.25; }

  // ---------- Weather ----------
  function makeWeather(cfg, startY, startDOY, nDays) {
    const C = CLIMATES[cfg.climate]; const r = mulberry32(cfg.seed * 7919 + 13);
    const out = []; let anom = gauss(r) * 1.5, wet = false;
    const hwS = cfg.heatwave.on ? cfg.heatwave.start : null;
    for (let i = 0; i < nDays; i++) {
      const t = new Date(Date.UTC(startY, 0, startDOY + i)); const y = t.getUTCFullYear(); const doy = doyOf(y, t.getUTCMonth() + 1, t.getUTCDate());
      const md = String(t.getUTCMonth() + 1).padStart(2, '0') + '-' + String(t.getUTCDate()).padStart(2, '0');
      anom = 0.75 * anom + gauss(r) * 1.7;
      const Tn = monthlyInterp(C.T, doy); const dtr = monthlyInterp(C.DTR, doy);
      let heat = 0;
      if (hwS) { const s = mdToDOY(y, hwS); const k = doy - s; if (k >= 0 && k < cfg.heatwave.days) heat = cfg.heatwave.dT * Math.sin(Math.PI * (k + 0.5) / cfg.heatwave.days) ** 0.5; }
      const pw = monthlyInterp(C.wetP, doy);
      const pWet = wet ? Math.min(0.85, pw + 0.25) : Math.max(0.05, pw - 0.15);
      wet = r() < pWet;
      let rain = 0; if (wet) { const mean = monthlyInterp(C.P, doy) / (30.4 * pw); rain = -Math.log(1 - r() * 0.999) * mean * cfg.rainFactor; if (rain < 0.2) rain = 0; }
      let inDrought = false;
      if (cfg.drought.on) { const a = mdToDOY(y, cfg.drought.start), b = mdToDOY(y, cfg.drought.end); if ((a <= b && doy >= a && doy <= b) || (a > b && (doy >= a || doy <= b))) { rain = 0; inDrought = true; } }
      if (heat > 0) rain = 0;
      let cloud = clamp((wet ? 0.75 + 0.25 * r() : 0.15 + 0.45 * r()) + cfg.cloudBias, 0, 1); if (heat > 0 || inDrought) cloud *= 0.5;
      const Tmean = Tn + anom + cfg.tempOffset + heat + (wet ? -0.8 : 0.4);
      const dtrEff = dtr * (1.25 - 0.6 * cloud);
      const windMean = cfg.windMean == null ? C.wind : cfg.windMean;
      let wind = Math.max(0.3, windMean * (0.6 + 0.8 * r()) + (wet ? 1.2 : 0));
      let gust = wind * (1.5 + 0.4 * r());
      if (r() < 0.008 * (wet ? 2 : 0.5) && doy > 90 && doy < 260) { gust = 14 + 10 * r(); wind = gust / 1.7; rain += wet ? 8 * r() : 0; }
      if (cfg.storm.on && md === cfg.storm.date) { gust = cfg.storm.gust; wind = gust / 1.6; rain = Math.max(rain, cfg.storm.rain); cloud = 1; }
      const ETo = Math.max(0.05, monthlyInterp(C.ETo, doy) * (1 + 0.035 * (cfg.tempOffset + heat + anom * 0.5)) * (1.15 - 0.35 * cloud));
      out.push({ date: t, y, doy, md, T: Tmean, Tmax: Tmean + dtrEff / 2, Tmin: Tmean - dtrEff / 2, rain, wind, gust, cloud, ETo, heat: heat > 0, drought: inDrought, dayLen: dayLength(C.lat, doy) });
    }
    return out;
  }

  // ---------- Season simulation ----------
  // Calendar weather for one whole season (1 Aug of year-1 .. 30 Sep of year), shared by every plot.
  function seasonWeather(cfg) {
    cfg = deepMerge(DEFAULTS, cfg || {});
    const y0 = cfg.year - 1; const n = Math.round((Date.UTC(cfg.year, 8, 30) - Date.UTC(y0, 7, 1)) / 864e5) + 1;
    return makeWeather(cfg, y0, doyOf(y0, 8, 1), n);
  }
  function simulate(userCfg, Wseason) {
    const cfg = deepMerge(DEFAULTS, userCfg || {});
    const crop = CROPS[cfg.crop]; const soil0 = SOILS[cfg.soil]; const soil = Object.assign({}, soil0, { taw: soil0.taw * (cfg.tawMul || 1) });
    const sowY = crop.winter ? cfg.year - 1 : cfg.year;
    const sowDOY = doyOf(sowY, crop.sow[0], crop.sow[1]) + (cfg.sowDOYshift | 0);
    const Wfull = Wseason || seasonWeather(cfg);
    const sowT = Date.UTC(sowY, 0, sowDOY);
    const startGi = clamp(Math.round((sowT - Wfull[0].date.getTime()) / 864e5), 0, Wfull.length - 30);
    const W = Wfull.slice(startGi);
    const r = mulberry32(cfg.seed * 104729 + 1);
    const seedRate = cfg.seedRate || crop.seedRate;
    const earl = 1 + 0.06 * (cfg.variety.earliness || 0);
    const resist = clamp(cfg.variety.resistance, 0, 1);

    let u = 0, bbch = 0, vern = 0, Dr = cfg.initMoist * soil.taw * 0.1, Zr = 0.1;
    let Nmin = 0, Napplied = 0, nni = 1.1, ksS = 1;
    let sev = 0.0, fhb = 0, bydvDays = 0, weedsAlive = 0, weedEmerged = false, lodged = 0, lodgeDir = r() * Math.PI * 2;
    let estab = 0, plants = 0, shootsPeak = 0, spikes = 0;
    let hotPre = 0, hotPost = 0, frostEar = 0, winterKill = 0;
    const acc = { nTil: [], nElong: [], nBoot: [], wElong: [], wBoot: [], wFill: [], wTil: [] };
    const avg = a => a.length ? a.reduce((s, x) => s + x, 0) / a.length : 1;
    const applied = {}; const events = []; const days = [];
    let protections = []; let pgrN = 0; let insectEff = 0; let doneDay = -1;
    const fungMap = { t0: 30, t1: 32, t2: 39, t3: 63 };
    let leafSenExtra = 0; let lastRain = 99;

    for (let i = 0; i < W.length; i++) {
      const w = W[i]; const pb = bbch;
      // --- development ---
      const Teff = clamp(w.T, 0, 26) - Math.max(0, w.T - 30) * 0.5;
      if (w.T > -1 && w.T < 10) vern += 1; else if (w.T >= 10 && w.T < 15) vern += 0.4;
      let m = 1;
      if (bbch >= 20 && bbch < 50) {
        const fP = crop.winter ? clamp((w.dayLen - 8) / (13.5 - 8), 0.15, 1) : clamp(0.55 + (w.dayLen - 12) / 8, 0.6, 1);
        const fV = crop.winter ? clamp(0.25 + vern / 50, 0.25, 1) : 1;
        m = fP * fV;
      }
      if (bbch >= 71) m *= 1 + 0.35 * (1 - ksS) + (w.Tmax > 30 ? 0.15 : 0);
      if (bbch < 10 && Dr > 0.6 * soil.taw * Zr) m *= 0.4; // dry seedbed slows emergence
      u += Math.max(0, Teff) * m * earl;
      bbch = Math.min(99, stageToBBCH(crop.stages, u));
      if (bbch >= 92 && doneDay < 0) doneDay = i;

      // --- establishment ---
      if (pb < 10 && bbch >= 10) {
        estab = clamp(0.88 - (Dr / (soil.taw * 0.1)) * 0.15 - (w.T < 5 ? 0.1 : 0), 0.55, 0.95);
        plants = seedRate * estab; events.push({ i, type: 'emerge', label: 'Emergence' }); weedEmerged = true;
        weedsAlive = cfg.weedSeedbank * (0.5 + 0.3 * r());
      }
      if (crop.winter && w.Tmin < crop.frostKill && bbch > 10 && bbch < 30) { const k = clamp((crop.frostKill - w.Tmin) * 0.06, 0, 0.5); plants *= 1 - k; winterKill += k; events.push({ i, type: 'frost', label: 'Winter-kill frost' }); }

      // --- management triggers ---
      const ev = (key, label, type) => { if (!applied[key]) { applied[key] = i; events.push({ i, type, label }); return true; } return false; };
      if (cfg.N.sowing > 0 && i === 0 && ev('Nsow', `N ${cfg.N.sowing} kg/ha (seedbed)`, 'N')) Napplied += cfg.N.sowing;
      const spring = !crop.winter || (w.doy > 50 && w.doy < 250);
      if (cfg.N.tiller > 0 && bbch >= 22 && spring && ev('Ntil', `N ${cfg.N.tiller} kg/ha (tillering)`, 'N')) Napplied += cfg.N.tiller;
      if (cfg.N.gs31 > 0 && bbch >= 30.5 && ev('N31', `N ${cfg.N.gs31} kg/ha (GS30-31)`, 'N')) Napplied += cfg.N.gs31;
      if (cfg.N.flag > 0 && bbch >= 37 && ev('Nflag', `N ${cfg.N.flag} kg/ha (flag leaf)`, 'N')) Napplied += cfg.N.flag;
      for (const k in fungMap) if (cfg.fung[k] && bbch >= fungMap[k] && ev('F' + k, `Fungicide ${k.toUpperCase()} (BBCH ${fungMap[k]})`, 'fung')) protections.push({ i, eff: k === 't3' ? 0.75 : 0.9 });
      if (cfg.herb.autumn && crop.winter && bbch >= 12 && ev('Ha', 'Herbicide (autumn, BBCH 12)', 'herb')) weedsAlive *= 0.07;
      if (cfg.herb.autumn && !crop.winter && bbch >= 13 && ev('Ha', 'Herbicide (BBCH 13)', 'herb')) weedsAlive *= 0.07;
      if (cfg.herb.spring && bbch >= 25 && spring && ev('Hs', 'Herbicide (spring, BBCH 25)', 'herb')) weedsAlive *= 0.1;
      if (cfg.pgr.gs31 && bbch >= 31 && ev('P31', 'PGR chlormequat (BBCH 31)', 'pgr')) pgrN += 1;
      if (cfg.pgr.gs37 && bbch >= 37 && ev('P37', 'PGR trinexapac (BBCH 37)', 'pgr')) pgrN += 0.8;
      if (cfg.insecticide && bbch >= 12 && ev('I', 'Insecticide (aphids, BBCH 12)', 'ins')) insectEff = 0.85;

      // --- water balance (FAO-56) ---
      if (bbch >= 1) Zr = clamp(0.1 + 0.9 * sstep(5, 55, bbch), 0.1, 1.0);
      const TAW = soil.taw * Zr, p = 0.55, RAW = p * TAW;
      let irr = 0;
      if (cfg.irrigation.mode === 'auto' && bbch >= cfg.irrigation.from && bbch <= cfg.irrigation.to && Dr > cfg.irrigation.trigger * TAW) { irr = cfg.irrigation.amount; events.push({ i, type: 'irr', label: `Irrigation ${irr} mm` }); }
      const Ks = Dr <= RAW ? 1 : clamp((TAW - Dr) / ((1 - p) * TAW), 0, 1);
      const canopy = sstep(10, 35, bbch) * (1 - 0.8 * sstep(80, 92, bbch));
      const Kc = kcOf(bbch) * (bbch < 10 ? 0.6 : 1);
      const ETc = Kc * w.ETo * (bbch < 20 ? 1 : Ks * (0.3 + 0.7 * canopy) + (1 - canopy) * 0.3);
      Dr = Dr - w.rain * 0.92 - irr + ETc; Dr = clamp(Dr, 0, TAW);
      ksS = ksS * 0.75 + Ks * 0.25;
      lastRain = (w.rain + irr) > 2 ? 0 : lastRain + 1;

      // --- nitrogen ---
      Nmin += clamp(0.2 * w.T / 10, 0, 0.35);
      const rec = 0.72 * (0.55 + 0.45 * ksS);
      const supply = cfg.N.soil + Nmin + Napplied * rec;
      const dem = Math.max(6, crop.Ntot * nDemandFrac(bbch));
      const nniNow = clamp(supply / dem, 0.25, 1.3);
      nni = bbch < 10 ? 1.1 : nni * 0.85 + nniNow * 0.15;

      // --- tillering / spikes ---
      if (bbch >= 10 && plants > 0) {
        if (bbch < 31) acc.nTil.push(Math.min(nni, 1.15)), acc.wTil.push(ksS);
        else if (bbch < 45) acc.nElong.push(Math.min(nni, 1.15)), acc.wElong.push(ksS);
        if (bbch >= 39 && bbch < 65) acc.nBoot.push(Math.min(nni, 1.1)), acc.wBoot.push(ksS);
        if (bbch >= 71 && bbch < 87) acc.wFill.push(ksS);
      }
      const weedComp = 1 - clamp(weedsAlive / (weedsAlive + 250), 0, 0.35);
      const densF = Math.pow(250 / Math.max(80, plants || 1), 0.45);
      const tillPerPlant = 1 + (crop.tillPot - 1) * densF * clamp(avg(acc.nTil), 0.4, 1.1) * (0.6 + 0.4 * avg(acc.wTil)) * weedComp;
      shootsPeak = plants * tillPerPlant;
      const surv = clamp(crop.tillSurv * (0.55 + 0.45 * clamp(avg(acc.nElong), 0.3, 1.1)) * (0.6 + 0.4 * avg(acc.wElong)) / Math.pow(densF, 0.15) * 1.08, 0.3, 0.95);
      const spikesFinal = Math.max(plants, shootsPeak * surv);
      const tillProgress = sstep(31, 45, bbch);
      spikes = lerp(shootsPeak, spikesFinal, tillProgress);

      // --- foliar disease (septoria / rusts) ---
      let prot = 0; for (const pr of protections) { const age = i - pr.i; prot = Math.max(prot, pr.eff * Math.exp(-age / 24)); }
      const sus = (0.35 + 0.9 * (1 - resist)) * (1 + 0.5 * Math.max(0, nni - 1.05));
      const active = bbch >= 25 && (!crop.winter || w.doy > 70) && bbch < 87;
      if (active) {
        const infect = (w.rain > 1 && w.T > 7 && w.T < 26 ? 1 : 0) + (w.T > 12 && w.cloud > 0.7 ? 0.3 : 0);
        sev = clamp(sev + (0.0006 * infect * sus + 0.11 * sev * (1 - sev) * sus * (0.4 + 0.6 * infect) * clamp((w.T - 4) / 12, 0, 1.2)) * (1 - prot), 0, 0.95);
      }
      // --- Fusarium head blight ---
      if (bbch >= 60 && bbch <= 70 && w.rain > 1.5 && w.T > 14) { const t3 = applied.Ft3 != null && i - applied.Ft3 < 12 ? 0.6 : 0; fhb = clamp(fhb + 0.05 * crop.fhbSus * (0.5 + (1 - resist)) * (1 - t3), 0, 0.6); }
      // --- BYDV (aphid vectors in warm autumn / spring) ---
      if (bbch >= 10 && bbch < 31 && w.T > 10 && (crop.winter ? (w.doy > 240) : true)) bydvDays += (w.T - 10) / 5;
      const bydv = clamp(bydvDays * 0.006 * (1 - insectEff), 0, 0.35);
      // --- weeds ---
      if (weedEmerged) weedsAlive *= (1 - 0.0015 * sstep(30, 60, bbch));
      // --- heat / frost at sensitive windows ---
      if (bbch >= 41 && bbch < 69 && w.Tmax > 30) hotPre += (w.Tmax - 30) / 3;
      if (bbch >= 69 && bbch < 87 && w.Tmax > 32) hotPost += (w.Tmax - 32) / 3;
      if (bbch >= 49 && bbch < 69 && w.Tmin < -1) frostEar += 1;
      leafSenExtra = clamp(leafSenExtra + (w.Tmax > 32 && bbch > 60 ? 0.02 : 0) + (ksS < 0.4 ? 0.01 : 0) - 0.003, 0, 0.5);

      // --- height ---
      const fN = 0.82 + 0.18 * clamp(avg(acc.nElong.length ? acc.nElong : acc.nTil), 0.3, 1) + 0.08 * Math.max(0, nni - 1);
      const fW = 0.68 + 0.32 * avg(acc.wElong.length ? acc.wElong : acc.wTil);
      const Hfinal = crop.Hpot * cfg.variety.height * fN * fW * (1 - 0.075 * pgrN) * (1 - 0.3 * bydv);
      const hFrac = bbch < 30 ? lerp(0.04, 0.12, sstep(10, 29, bbch)) : bbch < 39 ? lerp(0.12, 0.62, (bbch - 30) / 9) : bbch < 51 ? lerp(0.62, 0.84, (bbch - 39) / 12) : lerp(0.84, 1, sstep(51, 65, bbch));

      // --- lodging ---
      if (bbch >= 45) {
        const headLoad = 0.6 + 0.6 * sstep(65, 85, bbch);
        const risk = Math.pow(Hfinal / crop.Hpot, 2) * (0.7 + 0.9 * Math.max(0, nni - 0.9)) * Math.pow(spikes / 550, 0.4) * headLoad * (1.25 - 0.5 * cfg.variety.lodging) / crop.lodgeRes * (1 + sev * 0.4);
        const force = Math.max(0, w.gust - 11) / 10 * (0.5 + Math.min(1, w.rain / 15));
        const dl = clamp(force * risk * 0.22 - 0.03, 0, 0.6);
        if (dl > 0.01) { lodged = clamp(lodged + dl * (1 - lodged), 0, 0.85); events.push({ i, type: 'lodge', label: `Lodging +${Math.round(dl * 100)}%` }); lodgeDir = Math.atan2(Math.sin(lodgeDir) + 0.3 * (r() - 0.5), Math.cos(lodgeDir)); }
      }
      if (w.gust > 18) events.push({ i, type: 'storm', label: `Storm, gusts ${w.gust.toFixed(0)} m/s` });

      // --- yield components ---
      const gps = crop.gpsPot * clamp(0.45 + 0.55 * avg(acc.nBoot.length ? acc.nBoot : [nni]), 0.4, 1.05) * (0.45 + 0.55 * avg(acc.wBoot)) * Math.max(0.3, 1 - 0.06 * hotPre) * Math.max(0.4, 1 - 0.12 * frostEar) * (1 - fhb * 0.5) * (1 - 0.4 * bydv) * Math.pow(Math.min(1.4, (crop.seedRate * crop.tillPot * crop.tillSurv * 0.88) / Math.max(150, spikes)), 0.3);
      const tgw = crop.tgwPot * (0.55 + 0.45 * avg(acc.wFill)) * (1 - 0.55 * sev) * Math.max(0.45, 1 - 0.03 * hotPost) * (1 - 0.15 * lodged) * (1 - 0.3 * fhb) * (1 - 0.6 * leafSenExtra * 0.5);
      const weedLoss = clamp(0.004 * weedsAlive / (1 + 0.004 * weedsAlive / 0.4), 0, 0.4) * clamp(250 / Math.max(120, plants), 0.6, 1.5);
      const yieldT = spikes * gps * tgw / 1e5 * (1 - weedLoss) * (1 - 0.08 * lodged);

      days.push({
        i, date: w.date, md: w.md, doy: w.doy, das: i, T: w.T, Tmax: w.Tmax, Tmin: w.Tmin, rain: w.rain, irr, ETo: w.ETo, ETc, wind: w.wind, gust: w.gust, cloud: w.cloud, dayLen: w.dayLen, heat: w.heat, drought: w.drought,
        tu: u, bbch, stage: bbchText(bbch), Zr, TAW, Dr, Ks, ksS, soilWet: lastRain < 2 ? 1 : clamp(1 - Dr / TAW, 0, 1) * 0.7,
        nni, Napplied, plants, shoots: shootsPeak, spikes, spikesFinal, hFrac, Hfinal, height: Hfinal * hFrac,
        sev, fhb, bydv, weeds: weedsAlive, lodged, lodgeDir, prot,
        gps, tgw, yield: yieldT, weedLoss, hotPre, hotPost, leafSenExtra, winterKill, Kc
      });
      if (doneDay >= 0 && i > doneDay + 8) break;
    }
    return { cfg, crop, cropKey: cfg.crop, soil, days, events, sowDate: W[0].date, startGi };
  }

  const API = { CROPS, CLIMATES, SOILS, DEFAULTS, BBCH_TEXT, simulate, seasonWeather, bbchText, mulberry32, deepMerge, dayLength, clamp, lerp, sstep };
  if (typeof module !== 'undefined' && module.exports) module.exports = API; else root.CropSim = API;
})(typeof window !== 'undefined' ? window : globalThis);
