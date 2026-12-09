import type { ComponentChildren } from 'preact';
import { useEffect, useRef, useState } from 'preact/hooks';
import { loadPage, sourceByKey, termById, index, type Page } from '../content.ts';
import { parts } from '../outline.ts';
import { StatusBadge } from '../components/StatusBadge.tsx';
import { mountExplorers } from '../explorers/mount.tsx';

const KIND_LABEL: Record<string, string> = { chapter: 'Chapter', case: 'Case study', deep: 'Hard ideas, slowly', page: '' };

function formatAsOf(v?: string) {
  if (!v) return '';
  const [y, m] = v.split('-');
  return new Date(+y, +m - 1, 1).toLocaleDateString('en-GB', { month: 'long', year: 'numeric' });
}

export function Reader({ kind, id, section, fallback }: { kind: string; id: string; section?: string; fallback?: ComponentChildren }) {
  const [page, setPage] = useState<Page | null | undefined>(undefined);
  useEffect(() => {
    let live = true;
    setPage(undefined);
    loadPage(kind, id).then((p) => live && setPage(p));
    return () => { live = false; };
  }, [kind, id]);

  if (page === undefined) return <div class="page"><p class="loading" aria-live="polite">Loading</p></div>;
  if (page === null) {
    if (fallback) return <>{fallback}</>;
    const planned = parts.flatMap((p) => p.chapters).find((c) => c.id === id);
    return (
      <div class="page narrow">
        <h1 tabindex={-1}>{planned ? planned.title : 'Not written yet'}</h1>
        <p>{planned ? 'This chapter is planned but not written yet.' : 'There is no page at this address.'} <a href="#/">Back to the contents.</a></p>
      </div>
    );
  }
  const m = page.meta;
  const base = kind === 'chapter' ? `#/chapters/${id}` : kind === 'case' ? `#/cases/${id}` : kind === 'deep' ? `#/deep/${id}` : `#/${id}`;
  const toc = page.headings.filter((h) => h.level === 2);
  return (
    <div class="page reader">
      <header class="page-head">
        {KIND_LABEL[kind] && <p class="eyebrow">{KIND_LABEL[kind]}{typeof m.number === 'number' ? ` ${m.number}` : ''}</p>}
        <h1 tabindex={-1}>{m.title}</h1>
        {m.summary && <p class="lede">{m.summary}</p>}
        {m.asOf && <p class="asof-note">Claims about things that change (models, prices, hardware, markets) were checked as of <strong>{formatAsOf(m.asOf)}</strong>.</p>}
      </header>
      {toc.length > 2 && (
        <nav class="toc" aria-label="On this page">
          <p class="toc-title">On this page</p>
          <ol>{toc.map((h) => <li><a href={`${base}/${h.id}`}>{h.text}</a></li>)}</ol>
        </nav>
      )}
      <Article page={page} section={section} />
      <References page={page} />
      {kind === 'chapter' && <PrevNext id={id} />}
    </div>
  );
}

function Article({ page, section }: { page: Page; section?: string }) {
  const ref = useRef<HTMLElement>(null);
  useEffect(() => {
    const root = ref.current!;
    root.innerHTML = page.html;
    enhanceDeeper(root);
    const cleanupTerms = enhanceTerms(root);
    const cleanupExplorers = mountExplorers(root);
    return () => { cleanupTerms(); cleanupExplorers(); };
  }, [page]);
  useEffect(() => {
    if (!section) return;
    const el = ref.current?.querySelector<HTMLElement>(`#${CSS.escape(section)}`);
    if (el) {
      el.scrollIntoView({ block: 'start' });
      el.focus({ preventScroll: true });
    }
  }, [page, section]);
  return <article class="prose" ref={ref} />;
}

/** Each depth block can be opened on its own even when its depth is switched off. */
function enhanceDeeper(root: HTMLElement) {
  root.querySelectorAll<HTMLElement>('.deeper').forEach((sec, i) => {
    const label = sec.querySelector('.deeper-label')!;
    const body = sec.querySelector<HTMLElement>('.deeper-body')!;
    body.id = `deeper-${i}`;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'deeper-toggle';
    btn.setAttribute('aria-controls', body.id);
    btn.setAttribute('aria-expanded', 'false');
    btn.innerHTML = `${label.textContent} <span class="deeper-hint">show this part</span>`;
    btn.addEventListener('click', () => {
      const open = sec.classList.toggle('open');
      btn.setAttribute('aria-expanded', String(open));
      btn.querySelector('.deeper-hint')!.textContent = open ? 'hide this part' : 'show this part';
    });
    label.after(btn);
  });
}

/** Glossary terms show a short definition on hover or focus. */
function enhanceTerms(root: HTMLElement) {
  const tip = document.createElement('div');
  tip.className = 'term-tip';
  tip.id = 'term-tip';
  tip.setAttribute('role', 'tooltip');
  tip.hidden = true;
  document.body.append(tip);
  let current: HTMLElement | null = null;
  const show = (a: HTMLElement) => {
    const t = termById.get(a.dataset.term!);
    if (!t) return;
    current = a;
    tip.innerHTML = `<strong>${t.term}</strong> ${t.shortHtml}`;
    tip.hidden = false;
    a.setAttribute('aria-describedby', 'term-tip');
    const r = a.getBoundingClientRect();
    const w = Math.min(340, innerWidth - 24);
    tip.style.width = `${w}px`;
    tip.style.left = `${Math.max(12, Math.min(r.left + scrollX, scrollX + innerWidth - w - 12))}px`;
    tip.style.top = `${r.bottom + scrollY + 6}px`;
  };
  const hide = () => {
    tip.hidden = true;
    current?.removeAttribute('aria-describedby');
    current = null;
  };
  const over = (e: Event) => { const a = (e.target as HTMLElement).closest<HTMLElement>('a.term'); if (a) show(a); };
  const out = (e: Event) => { if ((e.target as HTMLElement).closest('a.term')) hide(); };
  const key = (e: KeyboardEvent) => { if (e.key === 'Escape') hide(); };
  root.addEventListener('mouseover', over);
  root.addEventListener('focusin', over);
  root.addEventListener('mouseout', out);
  root.addEventListener('focusout', out);
  document.addEventListener('keydown', key);
  return () => {
    tip.remove();
    document.removeEventListener('keydown', key);
  };
}

function References({ page }: { page: Page }) {
  if (!page.citeOrder.length) return null;
  return (
    <section class="references" aria-labelledby="refs-title">
      <h2 id="refs-title">Sources on this page</h2>
      <ol>
        {page.citeOrder.map((k) => {
          const s = sourceByKey.get(k);
          if (!s) return <li>{k}</li>;
          return (
            <li>
              <a href={`#/sources/${k}`}>{s.title}</a>
              {s.authors?.length ? <span class="muted">. {s.authors.slice(0, 3).join(', ')}{s.authors.length > 3 ? ' and others' : ''}</span> : null}
              {s.year ? <span class="muted">, {s.year}</span> : null} <StatusBadge status={s.status} /> {s.kind === 'marketing' && <span class="badge badge-marketing">vendor marketing</span>}
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function PrevNext({ id }: { id: string }) {
  const all = parts.flatMap((p) => p.chapters);
  const i = all.findIndex((c) => c.id === id);
  const written = new Set(index.pages.filter((p) => p.kind === 'chapter').map((p) => p.id));
  const prev = all[i - 1];
  const next = all[i + 1];
  return (
    <nav class="prevnext" aria-label="Chapters">
      {prev ? <a href={`#/chapters/${prev.id}`} rel="prev"><span>Previous</span>{prev.title}</a> : <span />}
      {next ? <a href={`#/chapters/${next.id}`} rel="next"><span>Next{written.has(next.id) ? '' : ' (planned)'}</span>{next.title}</a> : <span />}
    </nav>
  );
}
