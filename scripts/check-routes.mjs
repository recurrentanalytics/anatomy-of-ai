// Browser check of every route in the built site: console errors, axe audit, screenshots, offline.
// Usage: node scripts/check-routes.mjs [--screens] [--base http://localhost:4173/]
import { chromium } from 'playwright';
import AxeBuilder from '@axe-core/playwright';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const args = process.argv.slice(2);
const SCREENS = args.includes('--screens');
const baseArg = args.indexOf('--base');
let BASE = baseArg >= 0 ? args[baseArg + 1] : null;
const OUT = 'checks';
fs.mkdirSync(path.join(OUT, 'screens'), { recursive: true });

let server;
if (!BASE) {
  server = spawn('npx', ['vite', 'preview', '--port', '4173', '--strictPort'], { stdio: 'pipe' });
  await new Promise((res, rej) => {
    const t = setTimeout(() => rej(new Error('preview server did not start')), 20000);
    server.stdout.on('data', (d) => { if (String(d).includes('4173')) { clearTimeout(t); res(); } });
  });
  BASE = 'http://localhost:4173/';
}

const idx = JSON.parse(fs.readFileSync('src/generated/index.json', 'utf8'));
const hrefFor = (p) => (p.kind === 'chapter' ? `chapters/${p.id}` : p.kind === 'case' ? `cases/${p.id}` : p.kind === 'deep' ? `deep/${p.id}` : p.id);
const routes = [
  '', 'cases', 'deep', 'map', 'concepts', 'glossary', 'sources', 'no-such-page',
  ...idx.pages.map(hrefFor),
  ...idx.glossary.map((t) => `glossary/${t.id}`),
  ...idx.sources.map((s) => `sources/${s.key}`),
];
const unique = [...new Set(routes)];

const browser = await chromium.launch();
const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } });
const page = await ctx.newPage();
let current = '';
const problems = [];
page.on('console', (m) => { if (m.type() === 'error') problems.push({ route: current, type: 'console', text: m.text() }); });
page.on('pageerror', (e) => problems.push({ route: current, type: 'pageerror', text: e.message }));
page.on('requestfailed', (r) => problems.push({ route: current, type: 'request', text: `${r.url()} ${r.failure()?.errorText}` }));

const results = [];
for (const r of unique) {
  current = r || '(home)';
  await page.goto(`${BASE}#/${r}`);
  await page.waitForSelector('main h1', { timeout: 10000 }).catch(() => problems.push({ route: current, type: 'render', text: 'no h1 rendered' }));
  await page.waitForLoadState('networkidle');
  await page.waitForTimeout(150);
  // Open every depth block so axe audits hidden text too.
  await page.evaluate(() => { document.body.classList.add('show-engineer', 'show-code'); document.querySelectorAll('details').forEach((d) => (d.open = true)); });
  const axe = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'best-practice']).analyze();
  for (const v of axe.violations) problems.push({ route: current, type: `axe:${v.id}`, text: `${v.impact}: ${v.help} (${v.nodes.length} nodes) e.g. ${v.nodes[0]?.target}` });
  await page.evaluate(() => { document.body.classList.remove('show-engineer', 'show-code'); document.querySelectorAll('details').forEach((d) => (d.open = false)); });
  if (SCREENS) await page.screenshot({ path: path.join(OUT, 'screens', `${(r || 'home').replace(/\//g, '__')}.png`), fullPage: true });
  results.push({ route: current, violations: axe.violations.length });
}

// Offline: once the service worker is active, a reload with the network cut must still render.
await page.goto(BASE);
await page.evaluate(async () => { await navigator.serviceWorker?.ready; });
await page.reload();
await page.waitForTimeout(500);
await ctx.setOffline(true);
for (const r of ['', 'about', unique.find((x) => x.startsWith('chapters/')) ?? 'glossary']) {
  current = `offline:${r || 'home'}`;
  await page.goto(`${BASE}#/${r}`).catch((e) => problems.push({ route: current, type: 'offline', text: e.message }));
  const ok = await page.waitForSelector('main h1', { timeout: 5000 }).then(() => true).catch(() => false);
  if (!ok) problems.push({ route: current, type: 'offline', text: 'did not render offline' });
}
await ctx.setOffline(false);

// Mobile screenshots of a few key routes.
if (SCREENS) {
  const m = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true });
  const mp = await m.newPage();
  for (const r of ['', unique.find((x) => x.startsWith('chapters/')) ?? 'about']) {
    await mp.goto(`${BASE}#/${r}`);
    await mp.waitForSelector('main h1');
    await mp.screenshot({ path: path.join(OUT, 'screens', `mobile-${(r || 'home').replace(/\//g, '__')}.png`) });
  }
}

await browser.close();
server?.kill();
fs.writeFileSync(path.join(OUT, 'report.json'), JSON.stringify({ routes: results, problems }, null, 2));
const real = problems.filter((p) => !(p.route === 'no-such-page' && p.type === 'render'));
for (const p of real) console.log(`${p.route} [${p.type}] ${p.text}`);
console.log(`checked ${unique.length} routes + offline: ${real.length} problems`);
process.exit(real.length ? 1 : 0);
