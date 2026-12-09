// Two generated maps: how the atlas's pages link to each other, and how its glossary terms connect.
import { useState } from 'preact/hooks';
import { index, termById, routeFor, type PageMeta } from '../content.ts';
import { parts } from '../outline.ts';

const keyOf = (p: { kind: string; id: string }) => `${p.kind}:${p.id}`;

function wrap(text: string, max: number): string[] {
  const words = text.split(' ');
  const lines: string[] = [''];
  for (const w of words) {
    const cur = lines[lines.length - 1];
    if ((cur + ' ' + w).trim().length > max && cur) lines.push(w);
    else lines[lines.length - 1] = (cur + ' ' + w).trim();
  }
  return lines;
}

// ---------------------------------------------------------------- atlas map
export function AtlasMap() {
  const byKey = new Map(index.pages.map((p) => [keyOf(p), p]));
  const extras = index.pages.filter((p) => p.kind === 'case' || p.kind === 'deep').sort((a, b) => (a.kind === b.kind ? (a.order ?? 99) - (b.order ?? 99) : a.kind === 'case' ? -1 : 1));
  const rows: { title: string; items: PageMeta[] }[] = [
    ...parts.map((part) => ({ title: part.title, items: part.chapters.map((c) => byKey.get(`chapter:${c.id}`)).filter(Boolean) as PageMeta[] })),
    { title: 'Cases', items: extras.filter((p) => p.kind === 'case') },
    { title: 'Hard ideas', items: extras.filter((p) => p.kind === 'deep') },
  ];
  const W = 1060, nodeW = 136, nodeH = 54, rowH = 112, top = 30;
  const pos = new Map<string, { x: number; y: number }>();
  rows.forEach((row, r) => {
    const gap = (W - row.items.length * nodeW) / (row.items.length + 1);
    row.items.forEach((p, i) => pos.set(keyOf(p), { x: gap + i * (nodeW + gap), y: top + r * rowH }));
  });
  const H = top + rows.length * rowH;
  const edges: [string, string][] = [];
  for (const p of index.pages) for (const l of p.links ?? []) if (pos.has(keyOf(p)) && pos.has(l)) edges.push([keyOf(p), l]);
  const [active, setActive] = useState<string | null>(null);
  const near = (k: string) => !active || k === active || edges.some(([a, b]) => (a === active && b === k) || (b === active && a === k));
  const label = (p: PageMeta) => (p.kind === 'chapter' ? `${p.number}. ${p.title}` : p.title);

  return (
    <div class="page wide">
      <h1 tabindex={-1}>Map of the atlas</h1>
      <p class="lede">Every chapter, case and hard idea, and the links between them as the text itself makes them. Point at or tab to a page to see what it leads to and what leads to it.</p>
      <p class="small muted">Drawn automatically from the cross-references in each page; {edges.length} links in all. For how ideas connect at a finer grain, see the <a href="#/concepts">concept map</a>.</p>
      <div class="atlas-map-wrap">
        <svg viewBox={`0 0 ${W} ${H}`} class="atlas-map" role="group" aria-label="Map of the atlas: pages arranged by part, with lines for links between them">
          {rows.map((row, r) => <text x={8} y={top + r * rowH - 10} class="row-label">{row.title}</text>)}
          {edges.map(([a, b]) => {
            const s = pos.get(a)!, t = pos.get(b)!;
            const x1 = s.x + nodeW / 2, y1 = s.y + nodeH / 2, x2 = t.x + nodeW / 2, y2 = t.y + nodeH / 2;
            const on = active && (a === active || b === active);
            const bend = y1 === y2 ? -40 : 0;
            return <path d={`M${x1},${y1} Q${(x1 + x2) / 2 + bend / 2},${(y1 + y2) / 2 + bend} ${x2},${y2}`} class={on ? 'edge on' : active ? 'edge dim' : 'edge'} />;
          })}
          {rows.flatMap((row) => row.items.map((p) => {
            const k = keyOf(p), q = pos.get(k)!;
            const lines = wrap(label(p), 21);
            return (
              <a href={routeFor(p)} aria-label={`${label(p)}. Links to ${(p.links ?? []).filter((l) => pos.has(l)).map((l) => byKey.get(l)?.title).join(', ') || 'nothing'}`}
                onMouseEnter={() => setActive(k)} onMouseLeave={() => setActive(null)} onFocus={() => setActive(k)} onBlur={() => setActive(null)}
                class={near(k) ? 'node' : 'node dim'}>
                <rect x={q.x} y={q.y} width={nodeW} height={nodeH} rx={6} class={`kind-${p.kind}${k === active ? ' on' : ''}`} />
                <text text-anchor="middle">{lines.map((ln, i) => <tspan x={q.x + nodeW / 2} y={q.y + nodeH / 2 + (i - (lines.length - 1) / 2) * 13 + 4}>{ln}{i < lines.length - 1 ? ' ' : ''}</tspan>)}</text>
              </a>
            );
          }))}
        </svg>
      </div>
      <h2>The same links, as a list</h2>
      <ul class="map-list">
        {rows.flatMap((row) => row.items).map((p) => (
          <li><a href={routeFor(p)}>{label(p)}</a>{(p.links ?? []).length ? <> leads to {(p.links ?? []).map((l, i) => { const t = byKey.get(l); return t ? <>{i ? ', ' : ''}<a href={routeFor(t)}>{t.title}</a></> : null; })}.</> : '.'}</li>
        ))}
      </ul>
    </div>
  );
}

// ---------------------------------------------------------------- concept map
function neighbours(id: string): string[] {
  const out = new Set<string>(termById.get(id)?.see ?? []);
  for (const t of index.glossary) if (t.see?.includes(id)) out.add(t.id);
  out.delete(id);
  return [...out].filter((x) => termById.has(x));
}

export function ConceptMap({ id }: { id?: string }) {
  const center = id && termById.has(id) ? id : 'attention';
  const t = termById.get(center)!;
  const ring1 = neighbours(center);
  const ring2 = [...new Set(ring1.flatMap(neighbours))].filter((x) => x !== center && !ring1.includes(x)).slice(0, 18);
  const W = 840, H = 540, cx = W / 2, cy = H / 2, r1 = 150, r2 = 235;
  const place = (list: string[], r: number, off: number) => new Map(list.map((x, i) => { const a = off + (2 * Math.PI * i) / list.length, k = i % 2 ? 1.14 : 1; return [x, { x: cx + 1.4 * r * k * Math.cos(a), y: cy + 0.92 * r * k * Math.sin(a) }]; }));
  const p1 = place(ring1, r1, -Math.PI / 2), p2 = place(ring2, r2, -Math.PI / 2 + 0.17);
  const all = new Map([[center, { x: cx, y: cy }], ...p1, ...p2]);
  const lines: [string, string][] = [];
  for (const a of all.keys()) for (const b of neighbours(a)) if (all.has(b) && a < b) lines.push([a, b]);
  const homes = new Map<string, string[]>();
  for (const g of index.glossary) { const h = g.home ?? 'other'; homes.set(h, [...(homes.get(h) ?? []), g.id]); }
  const chapterTitle = (h: string) => index.pages.find((p) => p.kind === 'chapter' && p.id === h)?.title ?? h;
  const order = parts.flatMap((p) => p.chapters.map((c) => c.id));
  const node = (x: string, cls: string) => {
    const q = all.get(x)!; const term = termById.get(x)!.term;
    const w = Math.min(170, 14 + term.length * 7);
    return (
      <a href={`#/concepts/${x}`} class={`cnode ${cls}`} aria-label={`${term}${x === center ? ', the term in the centre' : ''}`}>
        <rect x={q.x - w / 2} y={q.y - 13} width={w} height={26} rx={13} />
        <text x={q.x} y={q.y + 4} text-anchor="middle">{term}</text>
      </a>
    );
  };
  return (
    <div class="page wide">
      <h1 tabindex={-1}>Concept map</h1>
      <p class="lede">The glossary's terms and the links between them. The chosen term sits in the centre, the terms it connects to directly around it, and their own connections in the outer ring. Choose any term to move to it.</p>
      <label class="concept-pick">Centre the map on
        <select value={center} onChange={(e) => { location.hash = `#/concepts/${(e.target as HTMLSelectElement).value}`; }}>
          {[...index.glossary].sort((a, b) => a.term.localeCompare(b.term)).map((g) => <option value={g.id}>{g.term}</option>)}
        </select>
      </label>
      <div class="concept-wrap">
        <svg viewBox={`0 0 ${W} ${H}`} class="concept-map" role="group" aria-label={`Concept map centred on ${t.term}`}>
          {lines.map(([a, b]) => { const s = all.get(a)!, e = all.get(b)!; const on = a === center || b === center; return <line x1={s.x} y1={s.y} x2={e.x} y2={e.y} class={on ? 'cedge on' : 'cedge'} />; })}
          {ring2.map((x) => node(x, 'outer'))}
          {ring1.map((x) => node(x, 'inner'))}
          {node(center, 'centre')}
        </svg>
      </div>
      <div class="concept-def">
        <h2>{t.term}</h2>
        <p dangerouslySetInnerHTML={{ __html: t.shortHtml }} />
        <p class="small"><a href={`#/glossary/${t.id}`}>Glossary entry</a>{t.home ? <> · explained in <a href={`#/chapters/${t.home}`}>{chapterTitle(t.home)}</a></> : null}</p>
      </div>
      <h2>All terms, by the chapter that explains them</h2>
      <div class="concept-index">
        {[...homes.keys()].sort((a, b) => order.indexOf(a) - order.indexOf(b)).map((h) => (
          <section>
            <h3>{chapterTitle(h)}</h3>
            <ul>{homes.get(h)!.map((x) => <li><a href={`#/concepts/${x}`} aria-current={x === center ? 'true' : undefined}>{termById.get(x)!.term}</a></li>)}</ul>
          </section>
        ))}
      </div>
    </div>
  );
}
