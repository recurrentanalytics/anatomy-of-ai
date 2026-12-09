// Compile content/ (Markdown + YAML) into JSON for the app, enforcing the atlas rules.
// Usage: tsx scripts/build-content.ts [--content <dir>] [--out <dir>] [--check]
// Exits non-zero on any lint error.
import fs from 'node:fs';
import path from 'node:path';
import * as yaml from 'js-yaml';
import { createHighlighter } from 'shiki';
import { lintText, parseCitations, type Issue, type LintCtx } from './content/lint.ts';
import { makeRenderer, expandExplorers, BOX_KINDS, type PageEnv } from './content/render.ts';
import { explorers as realExplorers } from '../src/explorers/registry.ts';

const args = process.argv.slice(2);
const opt = (name: string, def: string) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const ROOT = path.resolve(import.meta.dirname, '..');
const CONTENT = path.resolve(ROOT, opt('--content', 'content'));
const OUT = path.resolve(ROOT, opt('--out', 'src/generated'));
const CHECK_ONLY = args.includes('--check');
// Fixture runs skip the real explorer registry, whose citations point at the real sources.
const explorers: typeof realExplorers = args.includes('--no-explorers') ? {} : realExplorers;

const STATUSES = ['checked', 'excerpt', 'corroborated', 'to-check'] as const;
const KINDS = ['paper', 'report', 'datasheet', 'model-card', 'docs', 'standard', 'regulation', 'book', 'dataset', 'news', 'marketing', 'blog', 'filing'] as const;
const PAGE_KINDS: Record<string, { dir: string; needs: string[] }> = {
  chapter: { dir: 'chapters', needs: ['calc', 'confusion'] },
  case: { dir: 'cases', needs: ['calc', 'confusion'] },
  deep: { dir: 'deep-dives', needs: ['calc', 'confusion'] },
  page: { dir: 'pages', needs: [] },
};
// Front matter fields that are identifiers or dates, not prose.
const FM_NOT_PROSE = new Set(['id', 'kind', 'number', 'part', 'order', 'asOf', 'explorers', 'chapters', 'related', 'draft']);

type Source = {
  key: string; title: string; authors?: string[]; year?: number; publisher?: string; url?: string;
  kind: (typeof KINDS)[number]; status: (typeof STATUSES)[number]; note?: string; accessed?: string;
};
type GlossEntry = { id: string; term: string; aka?: string[]; short: string; see?: string[]; home?: string };

const issues: Issue[] = [];
const err = (file: string, rule: string, message: string, snippet = '') => issues.push({ file, rule, message, snippet, level: 'error' });
const warn = (file: string, rule: string, message: string, snippet = '') => issues.push({ file, rule, message, snippet, level: 'warn' });
const rel = (f: string) => path.relative(ROOT, f);

function readYaml<T>(f: string): T {
  return yaml.load(fs.readFileSync(f, 'utf8')) as T;
}

// ---------- sources ----------
const sourcesFile = path.join(CONTENT, 'sources.yaml');
const sourceList = (fs.existsSync(sourcesFile) ? readYaml<Source[]>(sourcesFile) : []) ?? [];
const sources = new Map<string, Source>();
for (const s of sourceList) {
  const f = rel(sourcesFile);
  if (!s.key || !/^[a-z0-9][\w.-]*$/.test(s.key)) err(f, 'source-key', `bad or missing key`, JSON.stringify(s).slice(0, 80));
  if (sources.has(s.key)) err(f, 'source-dup', `duplicate key ${s.key}`);
  if (!STATUSES.includes(s.status)) err(f, 'source-status', `${s.key}: status must be one of ${STATUSES.join(', ')}`);
  if (!KINDS.includes(s.kind)) err(f, 'source-kind', `${s.key}: kind must be one of ${KINDS.join(', ')}`);
  if (!s.title) err(f, 'source-title', `${s.key}: missing title`);
  if (!s.url && s.kind !== 'book') err(f, 'source-url', `${s.key}: missing url`);
  if (s.status === 'corroborated' && !/corroborat|confirmed|independent/i.test(s.note ?? '')) err(f, 'source-corroborated', `${s.key}: corroborated needs a note saying how`);
  if (s.status === 'checked' && !s.accessed) err(f, 'source-accessed', `${s.key}: checked sources need an accessed date`);
  if (s.status === 'checked' && !s.note) err(f, 'source-note', `${s.key}: checked sources need a note saying what was read (section or page)`);
  sources.set(s.key, s);
}
if (sources.has('derived') || sources.has('assume')) err(rel(sourcesFile), 'source-key', 'derived and assume are reserved keys');

const lintSources = new Map([...sources].map(([k, v]) => [k, { kind: v.kind, status: v.status }]));
const citedKeys = new Set<string>();
const ctxFor = (file: string): LintCtx => ({ file, sources: lintSources, issues, citedKeys });

// ---------- glossary ----------
const glossFile = path.join(CONTENT, 'glossary.yaml');
const glossList = (fs.existsSync(glossFile) ? readYaml<GlossEntry[]>(glossFile) : []) ?? [];
const glossary = new Map<string, GlossEntry>();
for (const g of glossList) {
  const f = rel(glossFile);
  if (!g.id || !/^[a-z0-9-]+$/.test(g.id)) err(f, 'gloss-id', `bad id`, String(g.id));
  if (glossary.has(g.id)) err(f, 'gloss-dup', `duplicate term ${g.id}`);
  if (!g.short) err(f, 'gloss-short', `${g.id}: missing short definition`);
  lintText(g.term, ctxFor(f), `glossary ${g.id} term`);
  lintText(g.short, ctxFor(f), `glossary ${g.id}`);
  glossary.set(g.id, g);
}
for (const g of glossList) for (const s of g.see ?? []) if (!glossary.has(s)) err(rel(glossFile), 'gloss-see', `${g.id}: see-also ${s} is not a term`);

// ---------- explorers ----------
// Every string with a space is linted as prose; every `cite` must resolve. Rendering happens after md exists.
function walkExplorer(v: unknown, f: string, where: string) {
  if (typeof v === 'string') {
    if (/\s/.test(v)) lintText(v, ctxFor(f), where);
  } else if (Array.isArray(v)) v.forEach((x, i) => walkExplorer(x, f, `${where}[${i}]`));
  else if (v && typeof v === 'object') {
    for (const [k, x] of Object.entries(v)) {
      if (k === 'cite') {
        const c = String(x);
        citedKeys.add(c);
        if (c !== 'derived' && c !== 'assume' && !sources.has(c)) err(f, 'unknown-source', `${where}.cite: unknown source "${c}"`);
      } else walkExplorer(x, f, `${where}.${k}`);
    }
  }
}
for (const [name, def] of Object.entries(explorers)) {
  const f = `src/explorers/registry.ts:${name}`;
  walkExplorer(def, f, name);
  if (!def.leavesOut?.trim()) err(f, 'explorer-scope', `${name}: leavesOut is required`);
  if (!def.presets.default) err(f, 'explorer-default', `${name}: needs a preset called default`);
}

// ---------- pages ----------
const hl = await createHighlighter({ themes: ['github-dark-high-contrast'], langs: ['python', 'yaml', 'json', 'bash', 'text', 'c', 'cpp', 'typescript'] });
const md = makeRenderer(hl);

type PageMeta = { id: string; kind: string; title: string; summary?: string; number?: number; part?: string; asOf?: string; order?: number; related?: string[]; chapters?: string[]; draft?: boolean };
const pages: { meta: PageMeta; html: string; env: PageEnv; file: string }[] = [];

function splitFrontMatter(src: string, file: string): [Record<string, unknown>, string, number] {
  const m = src.match(/^---\n([\s\S]*?)\n---\n?/);
  if (!m) {
    err(file, 'front-matter', 'missing front matter');
    return [{}, src, 0];
  }
  return [(yaml.load(m[1]) as Record<string, unknown>) ?? {}, src.slice(m[0].length), m[0].split('\n').length - 1];
}

function lintFrontMatter(fm: Record<string, unknown>, ctx: LintCtx, prefix = '') {
  for (const [k, v] of Object.entries(fm)) {
    if (FM_NOT_PROSE.has(k)) continue;
    if (typeof v === 'string') lintText(v, ctx, `front matter ${prefix}${k}`);
    else if (Array.isArray(v)) v.forEach((x, i) => (typeof x === 'string' ? lintText(x, ctx, `front matter ${k}[${i}]`) : x && typeof x === 'object' && lintFrontMatter(x as Record<string, unknown>, ctx, `${k}[${i}].`)));
    else if (v && typeof v === 'object') lintFrontMatter(v as Record<string, unknown>, ctx, `${k}.`);
    else if (typeof v === 'number') err(ctx.file, 'uncited-number', `front matter ${prefix}${k} is a bare number; write it as prose with a citation`);
  }
}

function lintTokens(tokens: ReturnType<typeof md.parse>, ctx: LintCtx, boxes: Set<string>) {
  let row: string[] | null = null;
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    const line = t.map ? ` line ${t.map[0] + 1}` : '';
    if (t.type === 'tr_open') row = [];
    else if (t.type === 'tr_close') {
      lintText(row!.join(' | '), ctx, `table row${line}`);
      row = null;
    } else if (t.type === 'inline') {
      if (row) row.push(t.content);
      else {
        const parent = tokens[i - 1]?.type ?? '';
        const where = parent.startsWith('heading') ? 'heading' : 'paragraph';
        lintText(t.content, ctx, `${where}${line}`);
      }
    } else if (t.type === 'container_box_open') {
      const m = t.info.trim().match(/^box\s+(\w+)\s*(.*)$/);
      if (!m || !BOX_KINDS[m[1]]) err(ctx.file, 'box-kind', `unknown box kind "${m?.[1]}"${line}; use ${Object.keys(BOX_KINDS).join(', ')}`);
      else {
        boxes.add(m[1]);
        lintText(m[2], ctx, `box title${line}`);
      }
    } else if (t.type === 'fence' || t.type === 'code_block') {
      const info = t.info ?? '';
      const cite = info.match(/\bcite=([\w.-]+)/)?.[1];
      const stripped = t.content.replace(/[A-Za-z_][\w]*\d[\w]*/g, ' ').replace(/#.*$/gm, ' ');
      if (/\d/.test(stripped) && !cite) err(ctx.file, 'uncited-code', `code block with numbers needs cite=key, cite=derived or cite=assume in its info string${line}`, t.content.split('\n')[0]);
      if (cite && cite !== 'derived' && cite !== 'assume' && !sources.has(cite)) err(ctx.file, 'unknown-source', `code block cites unknown @${cite}${line}`);
      if (cite) citedKeys.add(cite);
      if (/[–—]/.test(t.content)) err(ctx.file, 'no-dash', `em or en dash in code block${line}`);
    } else if (t.type === 'math_block') {
      const body = t.content.replace(/%.*$/gm, '').replace(/[_^]\{[^}]*\}|[_^]\d/g, ' ').replace(/\\(?:frac|sqrt)\{1\}/g, '');
      const { keys } = parseCitations(t.content);
      keys.forEach((k) => {
        citedKeys.add(k);
        if (k !== 'derived' && k !== 'assume' && !sources.has(k)) err(ctx.file, 'unknown-source', `math block cites unknown @${k}${line}`);
      });
      if (/\d/.test(body) && keys.length === 0) err(ctx.file, 'uncited-math', `display math with numbers needs a "% [@key]" comment inside it${line}`, t.content.split('\n')[0]);
    } else if (t.type === 'html_block' && !t.content.includes('explorer-mount')) {
      lintText(t.content, ctx, `html${line}`);
    }
  }
}

for (const [kind, { dir, needs }] of Object.entries(PAGE_KINDS)) {
  const d = path.join(CONTENT, dir);
  if (!fs.existsSync(d)) continue;
  for (const name of fs.readdirSync(d).filter((n) => n.endsWith('.md')).sort()) {
    const file = path.join(d, name);
    const f = rel(file);
    const [fm, body] = splitFrontMatter(fs.readFileSync(file, 'utf8'), f);
    const meta = { kind, ...fm } as PageMeta;
    if (!meta.id) meta.id = name.replace(/^\d+-/, '').replace(/\.md$/, '');
    if (!meta.title) err(f, 'front-matter', 'missing title');
    if (kind !== 'page' && !/^\d{4}-\d{2}(-\d{2})?$/.test(String(meta.asOf ?? ''))) err(f, 'as-of', 'asOf: YYYY-MM is required in front matter');
    if (kind === 'chapter' && typeof meta.number !== 'number') err(f, 'front-matter', 'chapters need a number');
    const ctx = ctxFor(f);
    lintFrontMatter(fm, ctx);

    const env: PageEnv = { citeOrder: [], terms: new Set(), explorers: [], headings: [], sources: new Map([...sources].map(([k, s]) => [k, s])), glossary };
    const expanded = expandExplorers(body, env, (ex, preset, line) => {
      if (!explorers[ex]) err(f, 'unknown-explorer', `unknown explorer "${ex}" at body line ${line}`);
      else if (!explorers[ex].presets[preset]) err(f, 'unknown-preset', `explorer "${ex}" has no preset "${preset}" (body line ${line}); presets: ${Object.keys(explorers[ex].presets).join(', ')}`);
    });
    const tokens = md.parse(expanded, env);
    const boxes = new Set<string>();
    lintTokens(tokens, ctx, boxes);
    for (const need of needs) if (!boxes.has(need)) err(f, 'required-box', `${kind} needs at least one "box ${need}"`);
    let html = '';
    try {
      html = md.renderer.render(tokens, md.options, env);
    } catch (e) {
      err(f, 'render', String((e as Error).message));
    }
    for (const t of env.terms) if (!glossary.has(t)) err(f, 'unknown-term', `glossary term "${t}" does not exist`);
    if (/\[\[|\[@/.test(html.replace(/<pre[\s\S]*?<\/pre>/g, '').replace(/<code[\s\S]*?<\/code>/g, ''))) err(f, 'unparsed-markup', 'a [[term]] or [@cite] was not parsed (unbalanced brackets?)');
    pages.push({ meta, html, env, file: f });
  }
}

// Page ids unique; related/chapters links resolve
const ids = new Map<string, string>();
for (const p of pages) {
  const key = `${p.meta.kind}:${p.meta.id}`;
  if (ids.has(key)) err(p.file, 'page-dup', `duplicate page id ${key}`);
  ids.set(key, p.file);
}
const chapterIds = new Set(pages.filter((p) => p.meta.kind === 'chapter').map((p) => p.meta.id));
for (const p of pages) for (const c of [...(p.meta.chapters ?? []), ...(p.meta.related ?? [])]) if (!chapterIds.has(c) && !pages.some((q) => q.meta.id === c)) err(p.file, 'bad-link', `related page "${c}" does not exist`);
for (const [name, def] of Object.entries(explorers)) if (!chapterIds.has(def.chapter) && pages.length) warn(`registry:${name}`, 'explorer-chapter', `explorer chapter "${def.chapter}" not written yet`);
for (const k of sources.keys()) if (!citedKeys.has(k)) warn(rel(sourcesFile), 'unused-source', `source ${k} is never cited`);

// ---------- report ----------
const errors = issues.filter((i) => i.level === 'error');
const warns = issues.filter((i) => i.level === 'warn');
for (const i of [...warns, ...errors]) {
  const tag = i.level === 'error' ? '\x1b[31merror\x1b[0m' : '\x1b[33mwarn \x1b[0m';
  console.log(`${tag} ${i.file} [${i.rule}] ${i.message}${i.snippet ? `\n        > ${i.snippet}` : ''}`);
}
const statusCount = Object.fromEntries(STATUSES.map((s) => [s, sourceList.filter((x) => x.status === s).length]));
console.log(`content: ${pages.length} pages, ${glossary.size} terms, ${sources.size} sources ${JSON.stringify(statusCount)}, ${Object.keys(explorers).length} explorers; ${errors.length} errors, ${warns.length} warnings`);
if (errors.length) process.exit(1);
if (CHECK_ONLY) process.exit(0);

// ---------- write ----------
fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(path.join(OUT, 'pages'), { recursive: true });
const usedBy = (pred: (p: (typeof pages)[number]) => boolean) => pages.filter(pred).map((p) => ({ kind: p.meta.kind, id: p.meta.id, title: p.meta.title }));
const glossEnv: PageEnv = { citeOrder: [], terms: new Set(), explorers: [], headings: [], sources: new Map(sources), glossary, citeLabel: 'key' };
function renderExplorer(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(renderExplorer);
  if (v && typeof v === 'object') {
    const o: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(v)) {
      o[k] = renderExplorer(x);
      if (typeof x === 'string' && /\s/.test(x)) o[`${k}Html`] = md.renderInline(x, glossEnv);
    }
    return o;
  }
  return v;
}
const index = {
  explorers: renderExplorer(explorers),
  built: new Date().toISOString().slice(0, 10),
  pages: pages.map((p) => ({
    ...p.meta,
    headings: p.env.headings.filter((h) => h.level === 2),
    // Pages this one links to in its text, for the atlas map.
    links: [...new Set([...p.html.matchAll(/href="#\/(chapters|cases|deep)\/([\w-]+)"/g)].map((m) => `${m[1] === 'chapters' ? 'chapter' : m[1] === 'cases' ? 'case' : 'deep'}:${m[2]}`))].filter((l) => l !== `${p.meta.kind}:${p.meta.id}`),
    terms: [...p.env.terms],
  })),
  glossary: [...glossary.values()].map((g) => ({
    ...g,
    shortHtml: md.renderInline(g.short, glossEnv),
    usedBy: usedBy((p) => p.env.terms.has(g.id)),
  })),
  sources: [...sources.values()].map((s) => ({ ...s, usedBy: usedBy((p) => p.env.citeOrder.includes(s.key)) })),
  stats: { statusCount, warnings: warns.length },
};
fs.writeFileSync(path.join(OUT, 'index.json'), JSON.stringify(index));
for (const p of pages) {
  fs.writeFileSync(
    path.join(OUT, 'pages', `${p.meta.kind}-${p.meta.id}.json`),
    JSON.stringify({ meta: p.meta, html: p.html, headings: p.env.headings, citeOrder: p.env.citeOrder, terms: [...p.env.terms], explorers: p.env.explorers }),
  );
}
console.log(`wrote ${rel(OUT)}`);
