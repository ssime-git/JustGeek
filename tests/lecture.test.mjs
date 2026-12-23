// Les scènes à manipuler de la série fine-tuning : chaque scène a un balisage, un comportement et une place.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

const root = new URL('../', import.meta.url);
const read = (path) => readFileSync(new URL(path, root), 'utf8');
const names = readdirSync(new URL('_includes/', root)).map((f) => f.match(/^scene-(\w+)\.html$/)?.[1]).filter(Boolean);
const posts = readdirSync(new URL('_posts/', root)).filter((f) => f.includes('fine-tuning-0')).map((f) => read(`_posts/${f}`));

test('chaque scène est montée par lecture.js et placée une seule fois dans un chapitre', () => {
  const js = read('assets/js/lecture.js');
  assert.ok(names.length > 0);
  for (const name of names) {
    assert.ok(read(`_includes/scene-${name}.html`).includes(`data-fig="${name}"`), name);
    assert.ok(js.includes(`scene('${name}'`), `${name} sans comportement`);
    const uses = posts.join('\n').split(`{% include scene-${name}.html %}`).length - 1;
    assert.equal(uses, 1, `${name} : ${uses} emplacement(s)`);
  }
});

test('chaque chapitre charge la feuille et le script des scènes', () => {
  assert.equal(posts.length, 7);
  for (const post of posts) assert.match(post, /^lecture: true$/m);
});

test('chapitre 2 : la scène des erreurs reprend les 72 réponses mesurées sans exemple', () => {
  const lots = JSON.parse(read('_includes/scene-erreurs.html').match(/<script[^>]*>([\s\S]*?)<\/script>/)[1]);
  const mesures = JSON.parse(read('_includes/atelier-consigne.html').match(/const DATA = (\{.*\});/)[1]);
  const attendu = Object.fromEntries(mesures.classes.map((nom) => [nom, []]));
  JSON.parse(read('assets/finetune/donnees.json')).validation.forEach(([texte], i) => {
    attendu[mesures.classes[mesures.true[i]]].push([texte, mesures.classes[mesures.modes[0][i]]]);
  });
  assert.deepEqual(lots, attendu);
  assert.deepEqual(Object.entries(lots).map(([nom, l]) => l.filter(([, r]) => r === nom).length), [12, 0, 6, 3, 10, 9]);
});
