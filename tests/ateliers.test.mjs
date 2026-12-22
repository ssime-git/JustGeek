import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const lab = (file) => readFileSync(new URL(`../_includes/${file}`, import.meta.url), 'utf8');
const scriptOf = (html) => html.match(/<script>([\s\S]*?)<\/script>/)[1];

function run(script, box) {
  runInNewContext(script, { document: { currentScript: { closest: () => box } } });
}

test('Atelier 2 : les quatre modes donnent les scores mesurés sur les 72 exemples', () => {
  const html = lab('atelier-consigne.html');
  const elements = {
    '[data-score]': { innerHTML: '' }, '[data-tokens]': { textContent: '' },
    '[data-note]': { textContent: '' }, '[data-list]': { innerHTML: '' },
  };
  const buttons = ['0', '2', '6', 'lora'].map((mode) => ({
    dataset: { mode }, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; },
    addEventListener(event, fn) { this[event] = fn; },
  }));
  const box = { querySelector: (s) => elements[s], querySelectorAll: (s) => s === '[data-mode]' ? buttons : [] };
  run(scriptOf(html), box);
  const read = () => ({ score: elements['[data-score]'].innerHTML, tokens: elements['[data-tokens]'].textContent, note: elements['[data-note]'].textContent });
  assert.match(read().score, /<strong>40 \/ 72<\/strong>.*55,6 %/);
  assert.equal(read().tokens, '87 tokens par requête');
  assert.match(elements['[data-list]'].innerHTML, /attendu datetime_query/);
  buttons[1].click();
  assert.match(read().score, /<strong>34 \/ 72<\/strong>.*47,2 %/);
  assert.equal(read().tokens, '211 tokens par requête');
  assert.match(read().note, /36 fois sur 72/);
  assert.equal(buttons[1].attrs['aria-pressed'], 'true');
  buttons[2].click();
  assert.match(read().score, /<strong>46 \/ 72<\/strong>.*63,9 %/);
  assert.equal(read().tokens, '464 tokens par requête');
  buttons[3].click();
  assert.match(read().score, /<strong>66 \/ 72<\/strong>.*91,7 %/);
  assert.equal(read().tokens, '87 tokens par requête');
  assert.match(read().note, /appris des poids/);
});

test('Atelier 3 : le contrôle reconnaît les trois lots, ignore casse et ponctuation, rejette une absente', () => {
  const html = lab('atelier-doublons.html');
  const elements = {
    '[data-input]': { value: '', addEventListener() {} },
    '[data-check]': { addEventListener(event, fn) { this[event] = fn; } },
    '[data-presets]': { innerHTML: '' },
    '[data-verdict]': { textContent: '', className: '' },
    '[data-key]': { textContent: '' },
    '[data-counts]': { textContent: '' },
  };
  const presetButtons = Array.from({ length: 5 }, (_, i) => ({
    dataset: { preset: String(i) }, addEventListener(event, fn) { this[event] = fn; },
  }));
  const box = {
    querySelector: (s) => elements[s],
    querySelectorAll: (s) => s === '[data-preset]' ? presetButtons : [],
  };
  run(scriptOf(html), box);
  const read = () => elements['[data-verdict]'].textContent;
  assert.equal(elements['[data-counts]'].textContent, '480 + 72 + 150 = 702 clés uniques contrôlées.');
  presetButtons[0].click();
  assert.match(read(), /lot apprentissage/);
  assert.ok(elements['[data-key]'].textContent.startsWith('Clé normalisée : '));
  presetButtons[1].click();
  assert.match(read(), /lot validation/);
  presetButtons[2].click();
  assert.match(read(), /lot test/);
  presetButtons[3].click();
  assert.match(read(), /Absente des 702 demandes/);
  const before = elements['[data-key]'].textContent;
  // Même clé malgré espaces, majuscules et ponctuation ajoutés.
  elements['[data-input]'].value = '  ' + elements['[data-input]'].value.toUpperCase() + ' !!! ';
  elements['[data-check]'].click();
  assert.equal(elements['[data-key]'].textContent, before);
  elements['[data-input]'].value = '   ';
  elements['[data-check]'].click();
  assert.match(read(), /Écris une demande/);
});

test('Atelier 6 : scores, F1 macro, filtre des erreurs et lecture d’un exemple', () => {
  const html = lab('atelier-test.html');
  const cells = [];
  const grid = {
    _html: '',
    addEventListener(event, fn) { this[event] = fn; },
    get innerHTML() { return this._html; },
    set innerHTML(v) {
      this._html = v;
      cells.length = 0;
      for (const [, i] of v.matchAll(/data-i="(\d+)"/g)) {
        cells.push({ dataset: { i }, attrs: {}, setAttribute(k, val) { this.attrs[k] = val; } });
      }
    },
  };
  const elements = {
    '[data-stats]': { innerHTML: '' }, '[data-detail]': { innerHTML: '' },
    '[data-grid]': grid, '[data-errors]': { checked: false, addEventListener(event, fn) { this[event] = fn; } },
  };
  const buttons = ['base', 'lora'].map((mode) => ({
    dataset: { mode }, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; },
    addEventListener(event, fn) { this[event] = fn; },
  }));
  const box = {
    querySelector: (s) => elements[s],
    querySelectorAll: (s) => s === '[data-mode]' ? buttons : cells,
  };
  run(scriptOf(html), box);
  const read = () => elements['[data-stats]'].innerHTML;
  assert.match(read(), /LoRA entraîné · <strong>136 \/ 150<\/strong> \(90,7 %\).*F1 macro 0,908.*0 invalide.*0 suppression/);
  assert.equal(cells.length, 150);
  buttons[0].click();
  assert.match(read(), /Base brute · <strong>60 \/ 150<\/strong> \(40,0 %\).*F1 macro 0,397.*4 invalides.*0 suppression/);
  elements['[data-errors]'].checked = true;
  elements['[data-errors]'].change();
  assert.equal(cells.length, 90);
  buttons[1].click();
  assert.equal(cells.length, 14);
  grid.click({ target: { closest: () => ({ dataset: { i: '27' } }) } });
  const detail = elements['[data-detail]'].innerHTML;
  assert.match(detail, /ma planification de fête/);
  assert.match(detail, /Attendu :<\/b> calendar_query/);
  assert.match(detail, /LoRA :<\/b> <span class="[^"]*">calendar_set/);
});

test('Atelier 7 : l’archive est valide avec les cinq pièces, alerte si une manque ou si la base est incluse', () => {
  const html = lab('atelier-archive.html');
  const ids = ['adapter', 'tokenizer', 'versions', 'sha', 'control', 'base'];
  const boxes = ids.map((id) => ({
    dataset: { item: id }, checked: id !== 'base',
    addEventListener(event, fn) { this[event] = fn; },
  }));
  const elements = {
    '[data-checks]': { innerHTML: '' },
    '[data-out]': { innerHTML: '', className: '' },
  };
  const box = { querySelector: (s) => elements[s], querySelectorAll: () => boxes };
  run(scriptOf(html), box);
  const htmlOut = () => elements['[data-out]'].innerHTML;
  assert.match(htmlOut(), /Archive valide : 4,2 Mo mesurés/);
  const tokenizer = boxes[1], base = boxes[5];
  tokenizer.checked = false; tokenizer.change();
  assert.match(htmlOut(), /Restauration incomplète/);
  assert.match(htmlOut(), /Tokenizer recopié/);
  tokenizer.checked = true; base.checked = true; tokenizer.change();
  assert.match(htmlOut(), /Le modèle de base n’entre pas dans l’archive/);
  base.checked = false; tokenizer.change();
  assert.match(htmlOut(), /Archive valide/);
});

test('Atelier 5 : entraînement réel dans la page, scores mesurés sur les 72 phrases de validation', () => {
  const html = lab('atelier-entrainement.html');
  const elements = {
    '[data-score]': { innerHTML: '' }, '[data-meta]': { textContent: '' },
    '[data-curve]': { innerHTML: '' }, '[data-note]': { textContent: '' },
  };
  const seg = () => {
    const s = {
      html: '', click: null,
      set innerHTML(v) { this.html = v; },
      addEventListener(event, fn) { this.click = fn; },
      choose(v) { this.click({ target: { closest: () => ({ dataset: { v: String(v) } }) } }); },
    };
    return s;
  };
  const segs = { n: seg(), epochs: seg(), lr: seg() };
  const train = { addEventListener(event, fn) { this.fn = fn; } };
  const box = {
    querySelector: (s) => s === '[data-train]' ? train : (elements[s] || segs[s.replace(/^\[data-(\w+)\]$/, '$1')]),
    querySelectorAll: () => [],
  };
  run(scriptOf(html), box);

  // Réglages par défaut : 480 phrases, 20 passes, pas 0,10.
  assert.match(segs.n.html, /data-v="480" aria-pressed="true"/);
  assert.match(segs.epochs.html, /data-v="20" aria-pressed="true"/);
  assert.match(segs.lr.html, /data-v="0.1" aria-pressed="true"/);
  train.fn();
  assert.match(elements['[data-score]'].innerHTML, /<strong>56 \/ 72<\/strong> \(77,8 %\)/);
  assert.match(elements['[data-meta]'].textContent, /480 phrases · 20 passes · pas 0,10 · 3 078 poids ajustés/);
  assert.match(elements['[data-note]'].textContent, /apprendre les phrases par cœur/);
  assert.match(elements['[data-curve]'].innerHTML, /class="jg-loss" points="[^"]+"/);
  assert.match(elements['[data-curve]'].innerHTML, /data-acc-end="56"/);
  // Les coordonnées SVG gardent un point décimal : une virgule casse la courbe.
  const svg = elements['[data-curve]'].innerHTML;
  for (const [, pts] of svg.matchAll(/ points="([^"]+)"/g)) {
    assert.equal(pts.split(' ').length, 20);
    for (const pt of pts.split(' ')) assert.match(pt, /^\d+\.\d,\d+\.\d$/);
  }
  for (const [, v] of svg.matchAll(/ (?:x|y|x1|x2|y1|y2|cx|cy)="([^"]+)"/g)) assert.match(v, /^\d+(\.\d+)?$/);

  // Une seule passe : déjà 56 / 72.
  segs.epochs.choose(1);
  train.fn();
  assert.match(elements['[data-score]'].innerHTML, /<strong>56 \/ 72<\/strong> \(77,8 %\)/);

  assert.match(elements['[data-note]'].textContent, /Une seule passe/);

  // 30 phrases, 1 passe : la donnée manque.
  segs.n.choose(30);
  train.fn();
  assert.match(elements['[data-score]'].innerHTML, /<strong>31 \/ 72<\/strong> \(43,1 %\)/);
  assert.match(elements['[data-note]'].textContent, /hasard/);

  // 30 phrases, 20 passes : 52,8 %.
  segs.epochs.choose(20);
  train.fn();
  assert.match(elements['[data-score]'].innerHTML, /<strong>38 \/ 72<\/strong> \(52,8 %\)/);

  // 480 phrases, 20 passes, pas 0,50 : 76,4 %.
  segs.n.choose(480);
  segs.lr.choose(0.5);
  train.fn();
  assert.match(elements['[data-score]'].innerHTML, /<strong>55 \/ 72<\/strong> \(76,4 %\)/);
  assert.match(elements['[data-note]'].textContent, /osciller/);
});
