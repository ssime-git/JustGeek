import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';

test('La correction de A affecte B, laisse C intacte et peut être annulée', () => {
  const script = readFileSync(new URL('../_includes/reveil.html', import.meta.url),'utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
  const buttons = [{},{}];
  const rows = Array.from({length:3}, () => {
    const labels = [{},{}];
    return {querySelector:()=>({style:{}}),querySelectorAll:()=>labels,labels};
  });
  const panel = {querySelectorAll:s=>s==='button'?buttons:rows,querySelector:()=>({})};
  runInNewContext(script,{document:{currentScript:{closest:()=>panel}}});
  const scores = () => rows.map(row=>parseInt(row.labels[0].textContent.split(' ')[1]));
  assert.deepEqual(scores(),[73,73,73]);
  buttons[0].onclick();
  assert.deepEqual(scores(),[57,57,73]);
  buttons[0].onclick();
  assert.deepEqual(scores(),[43,43,73]);
  buttons[1].onclick();
  assert.deepEqual(scores(),[73,73,73]);
});
