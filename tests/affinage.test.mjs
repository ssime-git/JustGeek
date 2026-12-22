import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { creer, REGLAGES } from '../assets/finetune/moteur.js';
import { scores } from '../assets/finetune/src/classifieur-simple.mjs';

const lire = (f) => readFileSync(new URL(`../assets/finetune/${f}`, import.meta.url));
const meta = JSON.parse(lire('modele.json')), d = JSON.parse(lire('donnees.json'));
const neuf = () => { const b = lire('modele.bin'); return creer(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), meta, lire('moteur.wasm')); };
const juste = (m, corrige) => m.noter(d.validation, corrige).filter((c, i) => c === d.validation[i][1]).length;
const m = await neuf();

test('Les trois lots sont complets et ne partagent aucune phrase', () => {
  const lots = [d.apprentissage, d.validation, d.test];
  assert.deepEqual(lots.map((l) => l.length), [480, 72, 150]);
  assert.equal(new Set(lots.flat().map(([t]) => t)).size, 702);
});

test('Le découpage garde le texte, accepte une phrase vide, un signe inconnu ou un texte trop long', () => {
  const morceaux = m.decouper("mon réveil est réglé, l'alarme aussi").map((i) => meta.morceaux[i]);
  assert.equal(morceaux.slice(1, -1).join('').replaceAll('▁', ' ').trim(), "mon réveil est réglé, l'alarme aussi");
  assert.deepEqual(m.decouper('  '), [0, 2]);
  assert.ok(m.decouper('annule 𒀀').includes(3));
  assert.equal(m.decouper('bonjour '.repeat(200)).length, 64);
});

test('La pente calculée correspond à la perte mesurée', () => {
  m.preparer(d.apprentissage.slice(0, 30).map((x) => x[0]), d.actions.map((a) => a.description));
  const { corr, pentes, nCorr, f32 } = m.interne;
  corr.forEach((p) => f32(p, nCorr).forEach((v, i, t) => { t[i] = v + Math.sin(i) * 0.02; }));
  pentes.forEach((p) => f32(p, nCorr).fill(0));
  const [texte, bonne] = d.apprentissage[1];
  m.lecon(texte, bonne, new Float32Array(6 * 384), new Float32Array(6), 1);
  const perte = () => -Math.log(m.predire(texte)[bonne]);
  corr.forEach((p, c) => {
    const g = f32(pentes[c], nCorr).slice(), v = f32(p, nCorr), avant = v.slice(), l = Math.hypot(...g), h = 0.01;
    v.forEach((_, i) => { v[i] = avant[i] + h * g[i] / l; }); const haut = perte();
    v.forEach((_, i) => { v[i] = avant[i] - h * g[i] / l; }); const bas = perte();
    v.set(avant);
    assert.ok(Math.abs((haut - bas) / (2 * h) / l - 1) < 0.01, `couche ${c}`);
  });
});

test('Trente exemples suffisent à améliorer la validation, et le point de départ reste consultable', () => {
  const lot = d.apprentissage.slice(0, 30);
  m.preparer(lot.map((x) => x[0]), d.actions.map((a) => a.description));
  const avant = juste(m, true);
  for (const _ of m.entrainer(lot, REGLAGES[30]));
  assert.equal(juste(m, false), avant);
  assert.ok(juste(m, true) >= avant + 5, `${avant} puis ${juste(m, true)}`);
});

test('Une correction sauvegardée redonne les mêmes réponses dans un moteur neuf', async () => {
  const controle = m.noter(d.validation), r = m.sauver({ n: 30, controle });
  assert.ok(r.byteLength < 130000);
  const autre = await neuf(), infos = autre.reprendre(r, 6);
  assert.equal(infos.n, 30);
  assert.deepEqual(infos.controle, controle);
  assert.deepEqual(autre.noter(d.validation), controle);
  assert.deepEqual(autre.noter(d.validation, false), m.noter(d.validation, false));
});

test('Une sauvegarde étrangère, tronquée ou abîmée est refusée', () => {
  const r = m.sauver({ n: 30 });
  assert.throws(() => m.reprendre(new ArrayBuffer(64), 6), /pas une sauvegarde/);
  assert.throws(() => m.reprendre(new ArrayBuffer(3), 6), /pas une sauvegarde/);
  assert.throws(() => m.reprendre(r.slice(0, r.byteLength - 4), 6), /incomplète/);
  const abime = r.slice(0); new Float32Array(abime)[abime.byteLength / 4 - 1] = NaN;
  assert.throws(() => m.reprendre(abime, 6), /abîmée/);
});

test('Le programme qui part de zéro obtient les scores publiés au chapitre 6', () => {
  assert.deepEqual([30, 120, 480].map((n) => scores(n).test), [84, 106, 116]);
});
