// Viewport screenshots of key states for review (not full pages): explorers, depth on, tooltip.
import { chromium } from 'playwright';
import { preview } from 'vite';
const s = await preview({ preview: { port: 4181 }, logLevel: 'silent' });
const base = s.resolvedUrls.local[0];
const b = await chromium.launch();
const p = await b.newPage({ viewport: { width: 1280, height: 900 }, deviceScaleFactor: 2 });
const shot = async (name) => p.screenshot({ path: `checks/screens/review-${name}.png` });
const at = async (sel) => { await p.locator(sel).first().scrollIntoViewIfNeeded(); await p.evaluate(() => window.scrollBy(0, -80)); await p.waitForTimeout(200); };

await p.goto(base + '#/chapters/foundations'); await p.waitForSelector('main h1'); await shot('ch0-top');
await at('.explorer-mount[data-explorer="number-format"] .explorer'); await p.waitForSelector('.nf-table'); await shot('ch0-numberformat');
await p.locator('.explorer-mount[data-preset="tiny-gradient"]').scrollIntoViewIfNeeded(); await p.evaluate(() => window.scrollBy(0, -80)); await shot('ch0-tiny');
await at('.ladder'); await p.waitForTimeout(300); await shot('ch0-ladder');
await at('.box-calc'); await shot('ch0-calc');
await p.locator('a.term').first().hover(); await p.waitForTimeout(150); await at('a.term'); await p.locator('a.term').first().hover(); await shot('ch0-tooltip');
await p.check('text=+ Engineer'); await at('.deeper-engineer'); await shot('ch0-engineer');
await p.goto(base + '#/chapters/follow-a-token'); await p.waitForSelector('.journey');
await at('.journey'); await shot('ch1-journey');
await p.click('button:has-text("Inside the GPU")'); await p.waitForTimeout(150); await shot('ch1-journey-gpu');
await p.goto(base + '#/sources'); await p.waitForSelector('main h1'); await shot('sources');
const m = await b.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true });
await m.goto(base + '#/chapters/follow-a-token'); await m.waitForSelector('.journey'); await m.locator('.journey').scrollIntoViewIfNeeded(); await m.screenshot({ path: 'checks/screens/review-mobile-journey.png' });
await b.close(); await s.close();
