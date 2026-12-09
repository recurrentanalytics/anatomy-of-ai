// Runs the content build on a deliberately broken fixture and asserts every rule fires.
import { spawnSync } from 'node:child_process';
const r = spawnSync('npx', ['tsx', 'scripts/build-content.ts', '--content', 'scripts/fixtures/bad', '--check', '--no-explorers'], { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
const out = r.stdout + r.stderr;
const expected = [
  'source-note', 'source-corroborated', 'gloss-see', 'as-of', 'required-box', 'unknown-term', 'unknown-source',
  'marketing-qualifier', 'undated-claim', 'no-dash', 'uncited-code', 'uncited-math', 'unknown-explorer',
];
const uncitedSnippets = ['3 problems', '15 trillion', '7 things', '80 GB of memory', '12 entries', '| 80 GB', '9 words', '16896'];
let failed = 0;
if (r.status === 0) { console.log('FAIL: build should exit non-zero'); failed++; }
for (const rule of expected) if (!out.includes(`[${rule}]`)) { console.log(`FAIL: rule ${rule} did not fire`); failed++; }
for (const s of uncitedSnippets) if (!out.split('\n').some((l, i, a) => a[i - 1]?.includes('[uncited-number]') && l.includes(s))) { console.log(`FAIL: uncited number not caught: ${s}`); failed++; }
if (/A plain sentence is fine/.test(out)) { console.log('FAIL: false positive on a sentence without numbers'); failed++; }
if (failed) { console.log(out); process.exit(1); }
console.log(`lint self-test: all ${expected.length + uncitedSnippets.length} checks fired`);
