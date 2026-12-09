import { useState } from 'preact/hooks';
import { index, termById, routeFor } from '../content.ts';

export function GlossaryIndex() {
  const [q, setQ] = useState('');
  const norm = q.trim().toLowerCase();
  const terms = [...index.glossary]
    .sort((a, b) => a.term.localeCompare(b.term))
    .filter((t) => !norm || t.term.toLowerCase().includes(norm) || t.aka?.some((x) => x.toLowerCase().includes(norm)) || t.short.toLowerCase().includes(norm));
  return (
    <div class="page narrow">
      <h1 tabindex={-1}>Glossary</h1>
      <p class="lede">Short definitions. Each links to the places in the atlas that use it.</p>
      <label class="search">
        <span>Filter terms</span>
        <input type="search" value={q} onInput={(e) => setQ((e.target as HTMLInputElement).value)} />
      </label>
      <p class="muted" aria-live="polite">{terms.length} {terms.length === 1 ? 'term' : 'terms'}</p>
      <dl class="glossary">
        {terms.map((t) => (
          <div>
            <dt><a href={`#/glossary/${t.id}`}>{t.term}</a>{t.aka?.length ? <span class="muted"> also {t.aka.join(', ')}</span> : null}</dt>
            <dd dangerouslySetInnerHTML={{ __html: t.shortHtml }} />
          </div>
        ))}
      </dl>
    </div>
  );
}

export function TermPage({ id }: { id: string }) {
  const t = termById.get(id);
  if (!t) return <div class="page narrow"><h1 tabindex={-1}>Unknown term</h1><p><a href="#/glossary">All terms</a></p></div>;
  return (
    <div class="page narrow">
      <p class="eyebrow"><a href="#/glossary">Glossary</a></p>
      <h1 tabindex={-1}>{t.term}</h1>
      {t.aka?.length ? <p class="muted">Also called {t.aka.join(', ')}.</p> : null}
      <p class="lede" dangerouslySetInnerHTML={{ __html: t.shortHtml }} />
      {t.see?.length ? (
        <>
          <h2>See also</h2>
          <ul class="inline-list">{t.see.map((s) => <li><a href={`#/glossary/${s}`}>{termById.get(s)?.term ?? s}</a></li>)}</ul>
        </>
      ) : null}
      <h2>Where it appears</h2>
      {t.usedBy.length ? <ul>{t.usedBy.map((p) => <li><a href={routeFor(p)}>{p.title}</a></li>)}</ul> : <p class="muted">Not yet used in a written page.</p>}
    </div>
  );
}
