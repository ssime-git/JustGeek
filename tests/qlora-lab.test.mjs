import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

const template = readFileSync(new URL('../_includes/qlora-lab.html', import.meta.url), 'utf8');
const script = template.match(/<script>([\s\S]+?)<\/script>/)[1];

function lab(mode) {
  const elements = {output:{}};
  for (const [,id,value] of template.matchAll(/id="(ft-[^"]+)"([^>]*)>/g)) {
    elements['#'+id] = {value:value.match(/value="([^"]+)"/)?.[1], style:{},
      setAttribute(key,v){ this[key]=v; }};
  }
  const box = {dataset:{lab:mode}, querySelector:key=>elements[key],
    addEventListener(event,fn){ this[event]=fn; }};
  runInNewContext(script,{document:{currentScript:{closest:()=>box}}});
  return (key,v)=>{
    if (key) elements['#ft-'+key].value=v;
    box.input();
    return elements.output.textContent.replace(/\s/g,' ');
  };
}

test('LoRA à rang 8 et seuil de parité',()=>{
  const read=lab('rank');
  assert.match(read(),/16 384 .*64/);
  assert.match(read('rank',9),/100,00 %/);
});
test('Grille uniforme et bornes exactes',()=>{
  const read=lab('bits');
  assert.match(read(),/16 niveaux .*0,3333 .*0,0367/);
  read('bits',2);
  for (const w of [-1,1]) assert.match(read('weight',w),/erreur absolue 0,0000/);
});
test('Facturation par session et par groupe',()=>{
  const read=lab('cost');
  assert.match(read(),/9,00 \$ au total/);
  assert.match(read('time',55),/11,00 \$ au total/);
});
