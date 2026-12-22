// Affinage (fine-tuning) d'un petit modèle de langue, en local. Fonctionne dans un Web Worker et dans Node.
// Le calcul lourd est dans moteur.wasm (source : src/moteur.c) ; ici : découpage du texte, décision, corrections.
const D = 384, R = 8, NMAX = 64, FORCE = 15, LOT = 16;
export const REGLAGES = { 30: 15, 120: 10, 480: 5 }; // nombre d'exemples -> nombre de passes
const PAS = 2e-3, LIBRES = 2; // seules les deux dernières couches reçoivent une correction

const SCEAU = 0x314c474a; // « JGL1 »
export function entete(r) {
  try {
    const [sceau, n] = new Uint32Array(r, 0, 2);
    if (sceau !== SCEAU) throw 0;
    return JSON.parse(new TextDecoder().decode(new Uint8Array(r, 8, n)));
  } catch { throw new Error('Ce fichier n’est pas une sauvegarde de l’atelier.'); }
}

function hasard(graine) {
  let a = graine >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const norme = (v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0)) || 1e-12;

export function decoupeur(morceaux, scores) {
  const rang = new Map(morceaux.map((m, i) => [m, i]));
  const inconnu = Math.min(...scores) - 10;
  const long = Math.max(...morceaux.map((m) => m.length));
  return (texte) => {
    const ids = [];
    for (const mot of texte.normalize('NFKC').replace(/[\u0000-\u0008\u000b\u000e-\u001f\u200b-\u200f\ufeff]/g, '').split(/\s+/).filter(Boolean)) {
      const s = '▁' + mot;
      const best = Array(s.length + 1).fill(-Infinity), prev = [], id = [];
      best[0] = 0;
      for (let i = 0; i < s.length; i++) {
        if (best[i] === -Infinity) continue;
        for (let j = i + 1; j <= Math.min(s.length, i + long); j++) {
          let r = rang.get(s.slice(i, j));
          if (r !== undefined && r < 4) r = undefined;
          if (r === undefined && j > i + 1) continue;
          const v = best[i] + (r === undefined ? inconnu : scores[r]);
          if (v > best[j]) { best[j] = v; prev[j] = i; id[j] = r === undefined ? 3 : r; }
        }
      }
      const suite = [];
      for (let j = s.length; j > 0; j = prev[j]) suite.push(id[j]);
      suite.reverse().forEach((t) => { if (t !== 3 || ids[ids.length - 1] !== 3) ids.push(t); });
    }
    return [0, ...ids.slice(0, NMAX - 2), 2];
  };
}

export async function creer(octets, meta, wasm) {
  const { instance } = await WebAssembly.instantiate(wasm, {});
  const x = instance.exports;
  const reserver = (n) => { const p = x.reserver(n); if (!p) throw new Error('Mémoire insuffisante.'); return p; };
  const f32 = (p, n) => new Float32Array(x.memory.buffer, p, n);
  const [oCouche, oCorr, oTrace] = [x.taille(0), x.taille(1), x.taille(2)];
  const places = new Map(meta.tenseurs.map((t) => [t.nom, t]));
  const lire = (nom, cible) => {
    const t = places.get(nom);
    if (t.forme.length === 1) { cible.set(new Float32Array(octets, t.debut, t.forme[0])); return; }
    const [n, m] = t.forme, e = new Float32Array(octets, t.debut, n), q = new Int8Array(octets, t.debut + 4 * n, n * m);
    for (let i = 0, k = 0; i < n; i++) for (let j = 0; j < m; j++, k++) cible[k] = q[k] * e[i];
  };
  const vec = (nom, n) => { const p = reserver(4 * n); lire(nom, f32(p, n)); return p; };

  const couches = [];
  for (let c = 0; c < meta.couches; c++) {
    const base = reserver(oCouche); let p = base;
    for (const nom of ['q', 'k', 'v', 'o', 'n1', 'i', 's', 'n2']) for (const y of ['w', 'b']) {
      const n = places.get(`${c}.${nom}.${y}`).forme.reduce((a, b) => a * b);
      lire(`${c}.${nom}.${y}`, f32(p, n)); p += 4 * n;
    }
    if (p - base !== oCouche) throw new Error('Modèle incompatible avec le moteur.');
    couches.push(base);
  }
  const tMots = places.get('mots'), nMots = tMots.forme[0];
  const echelles = new Float32Array(octets, tMots.debut, nMots), mots = new Int8Array(octets, tMots.debut + 4 * nMots, nMots * D);
  const positions = f32(vec('positions', meta.positions * D), meta.positions * D).slice(), type = f32(vec('type', D), D).slice();
  const ng = vec('norme.g', D), nb = vec('norme.b', D);
  const [e1, e2, gy, gx] = [0, 0, 0, 0].map(() => reserver(4 * NMAX * D)), inv = reserver(4 * NMAX);
  const traces = Array.from({ length: LIBRES }, () => reserver(oTrace));
  const nCorr = oCorr / 4;
  const corr = Array.from({ length: LIBRES }, () => reserver(oCorr)), pentes = corr.map(() => reserver(oCorr));
  const figees = meta.couches - LIBRES;
  const decouper = decoupeur(meta.morceaux, meta.scores);

  // Les premières couches ne changent jamais : on ne les calcule qu'une fois par phrase.
  const memoire = new Map();
  function debut(texte) {
    let r = memoire.get(texte);
    if (r) return r;
    const ids = decouper(texte), n = ids.length, a = f32(e1, n * D);
    ids.forEach((t, i) => { for (let j = 0; j < D; j++) a[i * D + j] = mots[t * D + j] * echelles[t] + positions[i * D + j] + type[j]; });
    x.normaliser(e2, e1, ng, nb, n, traces[0], inv);
    let [s, d] = [e2, e1];
    for (let c = 0; c < figees; c++) { x.avant(couches[c], 0, s, d, n, traces[0]); [s, d] = [d, s]; }
    r = { n, h: f32(s, n * D).slice() };
    memoire.set(texte, r);
    return r;
  }
  // Résumé d'une phrase : 384 nombres, moyenne des mots, ramenés à une longueur de 1.
  function resume(texte, corrige) {
    const { n, h } = debut(texte);
    f32(e1, n * D).set(h);
    let [s, d] = [e1, e2];
    for (let c = 0; c < LIBRES; c++) { x.avant(couches[figees + c], corrige ? corr[c] : 0, s, d, n, traces[c]); [s, d] = [d, s]; }
    const y = f32(s, n * D), m = new Float32Array(D);
    for (let i = 0; i < n; i++) for (let j = 0; j < D; j++) m[j] += y[i * D + j] / n;
    const l = norme(m);
    return { n, l, e: m.map((v) => v / l) };
  }

  let etat = null;
  function decision(e, tete = etat) {
    const u = e.map((v, j) => v - tete.centre[j]), l = norme(u);
    for (let j = 0; j < D; j++) u[j] /= l;
    const z = Array.from(tete.b, (b, c) => { let s = 0; for (let j = 0; j < D; j++) s += u[j] * tete.w[c * D + j]; return FORCE * s + b; });
    const max = Math.max(...z), p = z.map((v) => Math.exp(v - max)), t = p.reduce((a, b) => a + b);
    return { u, l, p: p.map((v) => v / t) };
  }

  // Point de départ, sans aucune bonne réponse : chaque action est représentée par sa description.
  function preparer(phrases, descriptions, graine = 1) {
    const centre = new Float32Array(D);
    for (const t of phrases) resume(t, false).e.forEach((v, j) => { centre[j] += v / phrases.length; });
    const C = descriptions.length, w = new Float32Array(C * D);
    descriptions.forEach((t, c) => { const v = resume(t, false).e.map((a, j) => a - centre[j]), l = norme(v); v.forEach((a, j) => { w[c * D + j] = a / l; }); });
    const tirage = hasard(graine);
    const gauss = () => Math.sqrt(-2 * Math.log(1 - tirage())) * Math.cos(2 * Math.PI * tirage());
    for (const p of corr) {
      const v = f32(p, nCorr).fill(0);
      for (let i = 0; i < D * R; i++) { v[i] = gauss() / Math.sqrt(D); v[2 * D * R + i] = gauss() / Math.sqrt(D); }
    }
    etat = { centre, w, b: new Float32Array(C), tirage };
    etat.initial = { centre, w: w.slice(), b: etat.b.slice() };
  }
  const predire = (texte, corrige = true) => decision(resume(texte, corrige).e, corrige ? etat : etat.initial).p;
  const meilleur = (p) => p.indexOf(Math.max(...p));
  const noter = (lot, corrige = true) => lot.map(([t]) => meilleur(predire(t, corrige)));

  // Une phrase : lire, répondre, mesurer l'erreur, la remonter jusqu'aux corrections.
  function lecon(texte, bonne, gw, gb, poids) {
    const { n, l, e } = resume(texte, true), { u, l: lu, p } = decision(e);
    const perte = -Math.log(Math.max(p[bonne], 1e-12)), gu = new Float32Array(D);
    p.forEach((v, c) => {
      const d = (v - (c === bonne ? 1 : 0)) * poids; gb[c] += d;
      for (let j = 0; j < D; j++) { gw[c * D + j] += FORCE * d * u[j]; gu[j] += FORCE * d * etat.w[c * D + j]; }
    });
    const projeter = (g, v, k) => { let s = 0; for (let j = 0; j < D; j++) s += g[j] * v[j]; for (let j = 0; j < D; j++) g[j] = (g[j] - s * v[j]) / k; };
    projeter(gu, u, lu); projeter(gu, e, l);
    const g = f32(gy, n * D);
    for (let i = 0; i < n; i++) for (let j = 0; j < D; j++) g[i * D + j] = gu[j] / n;
    let [s, d] = [gy, gx];
    for (let c = LIBRES - 1; c >= 0; c--) { x.retour(couches[figees + c], corr[c], pentes[c], traces[c], s, d, n); [s, d] = [d, s]; }
    return perte;
  }

  // Générateur : rend la main après chaque petit lot, pour afficher l'avancement.
  function* entrainer(exemples, passes) {
    const C = etat.b.length, gw = new Float32Array(C * D), gb = new Float32Array(C);
    const params = () => [...corr.map((p, i) => [f32(p, nCorr), f32(pentes[i], nCorr), PAS]), [etat.w, gw, 2 * PAS], [etat.b, gb, 2 * PAS]];
    const m = params().map(([v]) => [new Float32Array(v.length), new Float32Array(v.length)]);
    const total = Math.ceil(exemples.length / LOT) * passes; let k = 0;
    for (let passe = 1; passe <= passes; passe++) {
      const ordre = exemples.map((_, i) => i); let somme = 0;
      for (let i = ordre.length - 1; i > 0; i--) { const j = Math.floor(etat.tirage() * (i + 1)); [ordre[i], ordre[j]] = [ordre[j], ordre[i]]; }
      for (let i = 0; i < ordre.length; i += LOT) {
        const lot = ordre.slice(i, i + LOT);
        for (const [, g] of params()) g.fill(0);
        for (const j of lot) somme += lecon(exemples[j][0], exemples[j][1], gw, gb, 1 / lot.length);
        const frein = 1 - k / total; k++;
        const c1 = 1 - 0.9 ** k, c2 = 1 - 0.999 ** k;
        params().forEach(([v, g, pas], q) => {
          const [a, b] = m[q];
          for (let j = 0; j < v.length; j++) {
            a[j] = 0.9 * a[j] + 0.1 * g[j]; b[j] = 0.999 * b[j] + 0.001 * g[j] * g[j];
            v[j] -= pas * frein * (a[j] / c1) / (Math.sqrt(b[j] / c2) + 1e-8);
          }
        });
        yield { passe, passes, avancement: k / total };
      }
      yield { passe, passes, avancement: k / total, perte: somme / exemples.length, fin: true };
    }
  }
  // La sauvegarde ne contient que la correction : un en-tête JSON, puis environ 30 000 nombres.
  const champs = () => [...corr.map((p) => f32(p, nCorr)), etat.w, etat.b, etat.centre, etat.initial.w, etat.initial.b];
  function sauver(infos) {
    let tete = new TextEncoder().encode(JSON.stringify({ ...infos, format: 1, base: meta.source, revision: meta.revision }));
    const bourre = new Uint8Array(tete.length + (-tete.length & 3)).fill(32); bourre.set(tete); tete = bourre;
    const v = champs(), total = v.reduce((n, x) => n + x.length, 0);
    const r = new ArrayBuffer(8 + tete.length + 4 * total), vue = new Uint32Array(r, 0, 2);
    vue[0] = SCEAU; vue[1] = tete.length;
    new Uint8Array(r, 8, tete.length).set(tete);
    let p = 8 + tete.length;
    for (const x of v) { new Float32Array(r, p, x.length).set(x); p += 4 * x.length; }
    return r;
  }
  function reprendre(r, C) {
    const infos = entete(r);
    if (infos.base !== meta.source || infos.revision !== meta.revision) throw new Error('Cette sauvegarde a été faite avec un autre modèle de départ.');
    let p = 8 + new Uint32Array(r, 4, 1)[0];
    const tailles = [...corr.map(() => nCorr), C * D, C, D, C * D, C];
    if (r.byteLength !== p + 4 * tailles.reduce((a, b) => a + b)) throw new Error('Cette sauvegarde est incomplète.');
    const v = tailles.map((n) => { const x = new Float32Array(r.slice(p, p + 4 * n)); p += 4 * n; return x; });
    if (v.some((x) => x.some((y) => !Number.isFinite(y)))) throw new Error('Cette sauvegarde est abîmée.');
    corr.forEach((q, i) => f32(q, nCorr).set(v[i]));
    const [w, b, centre, wi, bi] = v.slice(corr.length);
    etat = { centre, w, b, tirage: hasard(1), initial: { centre, w: wi, b: bi } };
    return infos;
  }
  return { sauver, reprendre, decouper, debut, resume, preparer, predire, noter, entrainer, lecon, interne: { corr, pentes, nCorr, f32, etat: () => etat } };
}
