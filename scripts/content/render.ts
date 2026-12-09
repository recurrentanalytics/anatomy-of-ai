import MarkdownIt from 'markdown-it';
import container from 'markdown-it-container';
import katex from 'katex';
import type { Highlighter } from 'shiki';
import { parseCitations } from './lint.ts';

export const BOX_KINDS: Record<string, string> = {
  why: 'Why it matters',
  steps: 'Step by step',
  confusion: 'Common confusion',
  engineer: 'Engineer',
  code: 'In code',
  history: 'History',
  connects: 'Connects to',
  calc: 'By hand',
};
export const DEPTHS = ['engineer', 'code'] as const;

export type PageEnv = {
  citeOrder: string[]; // source keys in order of first appearance
  terms: Set<string>;
  explorers: { name: string; preset: string }[];
  headings: { id: string; text: string; level: number }[];
  sources: Map<string, { title: string; status: string; kind: string }>;
  glossary: Map<string, { term: string; short: string }>;
  /** 'key' shows the source key instead of a page-local number (glossary, explorers). */
  citeLabel?: 'number' | 'key';
};

export function slugify(s: string) {
  return s.toLowerCase().replace(/<[^>]+>/g, '').replace(/\[@[^\]]+\]/g, '').replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
}

function esc(s: string) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

export function makeRenderer(hl: Highlighter) {
  const md = new MarkdownIt({
    html: true,
    typographer: false, // typographer would introduce en and em dashes
    highlight: (code, lang) => {
      const raw = (lang || 'text').split(/\s+/)[0];
      const l = ({ cuda: 'cpp' } as Record<string, string>)[raw] ?? raw;
      try {
        return hl.codeToHtml(code, { lang: l, theme: 'github-dark-high-contrast' });
      } catch {
        return `<pre tabindex="0"><code>${esc(code)}</code></pre>`;
      }
    },
  });

  // Inline math $...$ and block math $$...$$
  md.inline.ruler.after('escape', 'math_inline', (state, silent) => {
    if (state.src[state.pos] !== '$' || state.src[state.pos + 1] === '$') return false;
    const end = state.src.indexOf('$', state.pos + 1);
    if (end < 0) return false;
    const body = state.src.slice(state.pos + 1, end);
    if (!body.trim() || /^\s|\s$/.test(body)) return false; // "$5 and $6" is money, not math
    if (!silent) {
      const t = state.push('math_inline', 'math', 0);
      t.content = body;
    }
    state.pos = end + 1;
    return true;
  });
  md.block.ruler.before('fence', 'math_block', (state, start, end, silent) => {
    const pos = state.bMarks[start] + state.tShift[start];
    if (state.src.slice(pos, pos + 2) !== '$$') return false;
    if (silent) return true;
    let line = start;
    let content = state.src.slice(pos + 2, state.eMarks[start]);
    let closed = content.trimEnd().endsWith('$$');
    if (closed) content = content.trimEnd().slice(0, -2);
    while (!closed && ++line < end) {
      const l = state.src.slice(state.bMarks[line] + state.tShift[line], state.eMarks[line]);
      if (l.trimEnd().endsWith('$$')) {
        content += '\n' + l.trimEnd().slice(0, -2);
        closed = true;
      } else content += '\n' + l;
    }
    const t = state.push('math_block', 'math', 0);
    t.content = content.trim();
    t.map = [start, line + 1];
    state.line = line + 1;
    return true;
  });
  md.renderer.rules.math_inline = (tokens, i) => katex.renderToString(tokens[i].content, { throwOnError: true, output: 'htmlAndMathml' });
  md.renderer.rules.math_block = (tokens, i) =>
    `<div class="math-block">${katex.renderToString(tokens[i].content.replace(/(^|[^\\])%.*$/gm, '$1').trim(), { throwOnError: true, displayMode: true, output: 'htmlAndMathml' })}</div>`;

  // Citations [@key], [@a; @b], [@key, p. 3]
  md.inline.ruler.before('link', 'cite', (state, silent) => {
    if (state.src.slice(state.pos, state.pos + 2) !== '[@') return false;
    const end = state.src.indexOf(']', state.pos);
    if (end < 0) return false;
    if (!silent) {
      state.pending = state.pending.replace(/\s+$/, ''); // hug the preceding word
      const t = state.push('cite', '', 0);
      t.content = state.src.slice(state.pos, end + 1);
    }
    state.pos = end + 1;
    return true;
  });
  md.renderer.rules.cite = (tokens, i, _o, env: any) => {
    const { keys, locators } = parseCitations(tokens[i].content);
    const parts = keys.map((k, j) => {
      if (k === 'derived') return `<span class="cite cite-derived" title="Calculated in the text">calc</span>`;
      if (k === 'assume') return `<span class="cite cite-assume" title="Illustrative assumption, not a measured fact">assumed</span>`;
      if (!env.citeOrder.includes(k)) env.citeOrder.push(k);
      const n = env.citeLabel === 'key' ? k : env.citeOrder.indexOf(k) + 1;
      const s = env.sources.get(k);
      const title = s ? `${s.title} (${s.status})${locators[j] ? ', ' + locators[j] : ''}` : k;
      return `<a class="cite cite-${s?.status ?? 'unknown'}" href="#/sources/${k}" title="${esc(title)}">${n}</a>`;
    });
    return `<sup class="cites">${parts.join('')}</sup>`;
  };

  // Glossary links [[term]] and [[term|text]]
  md.inline.ruler.before('link', 'term', (state, silent) => {
    if (state.src.slice(state.pos, state.pos + 2) !== '[[') return false;
    const end = state.src.indexOf(']]', state.pos);
    if (end < 0) return false;
    if (!silent) {
      const [id, text] = state.src.slice(state.pos + 2, end).split('|');
      const t = state.push('term', '', 0);
      t.meta = { id: id.trim(), text: (text ?? id).trim() };
    }
    state.pos = end + 2;
    return true;
  });
  md.renderer.rules.term = (tokens, i, _o, env: any) => {
    const { id, text } = tokens[i].meta as { id: string; text: string };
    env.terms.add(id);
    const g = env.glossary.get(id);
    return `<a class="term" href="#/glossary/${id}" data-term="${id}"${g ? ` aria-description="${esc(g.term)}"` : ''}>${md.renderInline(text, env)}</a>`;
  };

  // "As of" tags
  md.inline.ruler.before('text', 'asof', (state, silent) => {
    if (state.src.slice(state.pos, state.pos + 7) !== '{as of ') return false;
    const end = state.src.indexOf('}', state.pos);
    if (end < 0) return false;
    if (!silent) {
      const t = state.push('asof', '', 0);
      t.content = state.src.slice(state.pos + 7, end).trim();
    }
    state.pos = end + 1;
    return true;
  });
  md.renderer.rules.asof = (tokens, i) => {
    const v = tokens[i].content;
    const m = v.match(/^(\d{4})-(\d{2})$/);
    const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    const label = m ? `${months[+m[2] - 1]} ${m[1]}` : v;
    return `<span class="asof" title="This will change. Checked as of ${label}.">as of ${label}</span>`;
  };

  // Boxes ::: box kind Title  and depth blocks ::: deeper engineer|code
  md.use(container, 'box', {
    validate: (p: string) => /^box\s+\w+/.test(p.trim()),
    render: (tokens: any[], idx: number, _o: unknown, env: PageEnv) => {
      const t = tokens[idx];
      if (t.nesting !== 1) return '</div></aside>\n';
      const m = t.info.trim().match(/^box\s+(\w+)\s*(.*)$/);
      const kind = m[1];
      const title = m[2] ? md.renderInline(m[2], env) : '';
      return `<aside class="box box-${kind}"><div class="box-head"><span class="box-kind">${BOX_KINDS[kind] ?? kind}</span>${title ? `<span class="box-title">${title}</span>` : ''}</div><div class="box-body">\n`;
    },
  });
  md.use(container, 'deeper', {
    validate: (p: string) => /^deeper\s+(engineer|code)\b/.test(p.trim()),
    render: (tokens: any[], idx: number) => {
      const t = tokens[idx];
      if (t.nesting !== 1) return '</div></section>\n';
      const level = t.info.trim().split(/\s+/)[1];
      const label = level === 'engineer' ? '+ Engineer' : '+ In code';
      return `<section class="deeper deeper-${level}" data-depth="${level}"><div class="deeper-label">${label}</div><div class="deeper-body">\n`;
    },
  });

  // Headings get ids, collected for the table of contents
  md.renderer.rules.heading_open = (tokens, i, _o, env: any) => {
    const t = tokens[i];
    const inline = tokens[i + 1];
    const text = inline.children?.filter((c) => c.type === 'text' || c.type === 'code_inline').map((c) => c.content).join('') ?? inline.content;
    let id = slugify(text);
    while (env.headings.some((h: { id: string }) => h.id === id)) id += '-x';
    const level = +t.tag.slice(1);
    if (level <= 3) env.headings.push({ id, text, level });
    return `<${t.tag} id="${id}" tabindex="-1">`;
  };

  // Tables scroll horizontally on narrow screens
  md.renderer.rules.table_open = (_t, _i, _o, env: any) => {
    env.tableCount = (env.tableCount ?? 0) + 1;
    return `<div class="table-wrap" tabindex="0" role="region" aria-label="Table ${env.tableCount}"><table>`;
  };
  md.renderer.rules.table_close = () => '</table></div>';

  return md;
}

/** Replace explorer embed lines before parsing. */
export function expandExplorers(src: string, env: PageEnv, onRef: (name: string, preset: string, line: number) => void) {
  return src.split('\n').map((line, n) => {
    const m = line.match(/^\{\{explorer\s+([\w-]+)(?:\s+preset="([\w-]+)")?\s*\}\}\s*$/);
    if (!m) return line;
    const name = m[1];
    const preset = m[2] ?? 'default';
    onRef(name, preset, n + 1);
    env.explorers.push({ name, preset });
    return `<div class="explorer-mount" data-explorer="${name}" data-preset="${preset}"></div>\n`;
  }).join('\n');
}
