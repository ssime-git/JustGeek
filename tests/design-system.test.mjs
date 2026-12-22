// Design-system freeze: keeps every stylesheet on the tokens defined in css/main.css.
// See DESIGN-SYSTEM.md for the rules this enforces.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';

const root = new URL('../', import.meta.url);
const read = (path) => readFileSync(new URL(path, root), 'utf8');

const MAIN = 'css/main.css';
const SHEETS = [
  MAIN,
  'assets/css/agent-demos.css',
  'assets/css/codecoach-2026.css',
  'assets/css/rag-interactive.css',
  'assets/css/transformer-demo.css',
  'assets/css/lecture.css',
];

// keep newlines so reported line numbers match the source file
const stripComments = (css) => css.replace(/\/\*[\s\S]*?\*\//g, (c) => c.replace(/[^\n]/g, ''));
const stripUrls = (css) => css.replace(/url\((?:"[^"]*"|'[^']*'|[^)]*)\)/g, 'url()');

// The two token blocks: the first `body {` and `body.dark-mode {` rules of main.css.
function tokenBlocks(css) {
  const blocks = [];
  for (const selector of [/(^|\n)body\s*\{/, /(^|\n)body\.dark-mode\s*\{/]) {
    const match = selector.exec(css);
    assert.ok(match, `token block ${selector} missing in ${MAIN}`);
    const start = match.index + match[0].length;
    blocks.push(css.slice(start, css.indexOf('}', start)));
  }
  return blocks;
}

const mainCss = stripComments(read(MAIN));
const [lightTokens, darkTokens] = tokenBlocks(mainCss);
const declared = (block) => new Set([...block.matchAll(/--([\w-]+)\s*:/g)].map((m) => m[1]));
const lightNames = declared(lightTokens);
const darkNames = declared(darkTokens);

const withoutTokens = (path) => {
  let css = stripUrls(stripComments(read(path)));
  if (path === MAIN) {
    css = css.replace(lightTokens, '').replace(darkTokens, '');
  }
  return css;
};

const lineOf = (css, index) => css.slice(0, index).split('\n').length;
const report = (path, css, matches) =>
  matches.map((m) => `${path}:${lineOf(css, m.index)} ${m[0]}`).join('\n');

test('colors are only declared in the token blocks', () => {
  const color = /#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\(|(?<![-\w])(?:white|black)(?![-\w])/g;
  for (const path of SHEETS) {
    const css = withoutTokens(path);
    const hits = [...css.matchAll(color)];
    assert.equal(hits.length, 0, `raw colors outside tokens:\n${report(path, css, hits)}`);
  }
});

test('font-family always uses a --font-* token', () => {
  for (const path of SHEETS) {
    const css = withoutTokens(path);
    const hits = [...css.matchAll(/font-family\s*:\s*([^;}]+)/g)].filter(
      (m) => !/^(var\(--font-[\w-]+\)|inherit)(\s*!important)?\s*$/.test(m[1].trim()),
    );
    assert.equal(hits.length, 0, `hard-coded font stacks:\n${report(path, css, hits)}`);
  }
});

test('border-radius always uses --radius / --radius-round', () => {
  for (const path of SHEETS) {
    const css = withoutTokens(path);
    const hits = [...css.matchAll(/border-radius\s*:\s*([^;}]+)/g)].filter(
      (m) => !/^(var\(--radius(-round)?\)|0|inherit)$/.test(m[1].trim()),
    );
    assert.equal(hits.length, 0, `raw radii:\n${report(path, css, hits)}`);
  }
});

test('no thick accent bars (borders stay 1px)', () => {
  for (const path of SHEETS) {
    const css = withoutTokens(path);
    const hits = [...css.matchAll(/border(?:-(?:left|right|top|bottom))?\s*:\s*([2-9]|\d{2,})px/g)];
    assert.equal(hits.length, 0, `borders thicker than 1px:\n${report(path, css, hits)}`);
  }
});

test('dark palette only overrides tokens that exist in light', () => {
  const unknown = [...darkNames].filter((name) => !lightNames.has(name));
  assert.deepEqual(unknown, [], `dark-only tokens: ${unknown.join(', ')}`);
});

test('inline style="" attributes in pages and posts follow the same rules', () => {
  const dirs = ['_posts', '_layouts', '_includes', 'blog', '.'];
  const files = dirs.flatMap((dir) =>
    readdirSync(new URL(`${dir}/`, root))
      .filter((name) => /\.(html|md)$/.test(name))
      .map((name) => (dir === '.' ? name : `${dir}/${name}`)),
  );
  const banned = /#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\(|(?<![-\w])(?:white|black)(?![-\w])|border-radius|font-family/;
  const offenders = [];
  for (const path of files) {
    const src = read(path);
    for (const m of src.matchAll(/style="([^"]*)"/g)) {
      if (banned.test(m[1])) offenders.push(`${path}:${lineOf(src, m.index)} ${m[0]}`);
    }
  }
  assert.deepEqual(offenders, [], 'inline styles must use tokens / classes');
});

test('every var(--x) without fallback is defined', () => {
  for (const path of SHEETS) {
    const raw = stripComments(read(path));
    const local = declared(raw);
    const missing = [...raw.matchAll(/var\(--([\w-]+)\s*\)/g)]
      .map((m) => m[1])
      .filter((name) => !lightNames.has(name) && !local.has(name));
    assert.deepEqual([...new Set(missing)], [], `${path} uses undefined tokens`);
  }
});
