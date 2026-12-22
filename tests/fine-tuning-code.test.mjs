// Le code Python des chapitres 2 à 7 doit être celui du notebook, mot pour mot.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = (path) => readFileSync(new URL(`../${path}`, import.meta.url), 'utf8');
const notebook = JSON.parse(read('assets/justgeek-qlora.ipynb')).cells
  .filter((c) => c.cell_type === 'code').map((c) => c.source.join('')).join('\n');

for (let n = 2; n <= 7; n++) {
  test(`chapitre ${n} : chaque bloc Python existe dans le notebook`, () => {
    const blocs = [...read(`_posts/2026-12-22-fine-tuning-0${n}.md`).matchAll(/~~~python\n([\s\S]*?)\n~~~/g)].map((m) => m[1]);
    assert.ok(blocs.length > 0);
    for (const bloc of blocs) assert.ok(notebook.includes(bloc), `bloc absent du notebook :\n${bloc}`);
  });
}
