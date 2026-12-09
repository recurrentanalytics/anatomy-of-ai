import { index, routeFor } from '../content.ts';

export function Collection({ kind, title, intro }: { kind: string; title: string; intro: string }) {
  const items = index.pages.filter((p) => p.kind === kind).sort((a, b) => (a.order ?? 99) - (b.order ?? 99));
  return (
    <div class="page narrow">
      <h1 tabindex={-1}>{title}</h1>
      <p class="lede">{intro}</p>
      {items.length ? (
        <ul class="tiles">
          {items.map((p) => <li><a href={routeFor(p)}><strong>{p.title}</strong><span>{p.summary}</span></a></li>)}
        </ul>
      ) : (
        <p class="muted">None written yet. These come after the chapters.</p>
      )}
    </div>
  );
}

export function Planned({ title }: { title: string }) {
  return (
    <div class="page narrow">
      <h1 tabindex={-1}>{title}</h1>
      <p class="muted">Planned, not written yet.</p>
    </div>
  );
}
