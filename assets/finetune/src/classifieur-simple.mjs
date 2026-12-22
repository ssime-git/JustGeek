// Point de comparaison du chapitre 6 : un classifieur de 3 078 poids qui part de zéro.
// Usage : node assets/finetune/src/classifieur-simple.mjs
import { readFileSync } from 'node:fs';

const d = JSON.parse(readFileSync(new URL('../donnees.json', import.meta.url), 'utf8'));
const K = 6, D = 512, J = D + 1, PASSES = 20, PAS = 0.1, SEED = 1337;

function h32(s) {
  let h = 5381;
  for (let i = 0; i < s.length; i++) h = ((h * 33) ^ s.charCodeAt(i)) >>> 0;
  return h;
}
function encode(text) {
  const toks = text.toLowerCase().replace(/[^\p{L}\p{N}_]+/gu, ' ').trim().split(' ').filter(Boolean);
  const set = new Set();
  for (let i = 0; i < toks.length; i++) {
    set.add(h32('w:' + toks[i]) % D);
    if (i + 1 < toks.length) set.add(h32('b:' + toks[i] + '_' + toks[i + 1]) % D);
  }
  set.add(D);
  return Array.from(set);
}
function mulberry32(a) {
  return function () {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

const coder = (lot) => lot.map(([t, y]) => [encode(t), y]);
const TRAIN = coder(d.apprentissage), DEV = coder(d.validation), TEST = coder(d.test);

function exactitude(W, set) {
  let ok = 0;
  for (const [xs, y] of set) {
    let best = 0, zBest = -Infinity;
    for (let k = 0; k < K; k++) {
      const Wk = W[k]; let z = 0;
      for (let i = 0; i < xs.length; i++) z += Wk[xs[i]];
      if (z > zBest) { zBest = z; best = k; }
    }
    if (best === y) ok++;
  }
  return ok;
}

function fit(n, epochs, lr) {
  const W = [];
  for (let k = 0; k < K; k++) W.push(new Float64Array(J));
  const rnd = mulberry32(SEED);
  const order = Array.from({ length: n }, (_, i) => i);
  for (let ep = 0; ep < epochs; ep++) {
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
    }
    for (let oi = 0; oi < n; oi++) {
      const [xs, y] = TRAIN[order[oi]];
      const z = new Array(K);
      let m = -Infinity;
      for (let k = 0; k < K; k++) {
        const Wk = W[k]; let s = 0;
        for (let i = 0; i < xs.length; i++) s += Wk[xs[i]];
        z[k] = s; if (s > m) m = s;
      }
      let sum = 0;
      for (let k = 0; k < K; k++) { z[k] = Math.exp(z[k] - m); sum += z[k]; }
      for (let k = 0; k < K; k++) z[k] /= sum;
      for (let k = 0; k < K; k++) {
        const g = z[k] - (k === y ? 1 : 0);
        if (Math.abs(g) < 1e-9) continue;
        const Wk = W[k];
        for (let i = 0; i < xs.length; i++) Wk[xs[i]] -= lr * g;
      }
    }
  }
  return W;
}

export function scores(n) {
  const W = fit(n, PASSES, PAS);
  return { validation: exactitude(W, DEV), test: exactitude(W, TEST) };
}
if (process.argv[1] === new URL(import.meta.url).pathname) {
  for (const n of [30, 120, 480]) { const s = scores(n); console.log(`${n} exemples : ${s.validation} / 72 en validation, ${s.test} / 150 au test`); }
}
