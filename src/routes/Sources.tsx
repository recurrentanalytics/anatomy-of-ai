import { useState } from 'preact/hooks';
import { index, sourceByKey, routeFor, STATUS_LABEL } from '../content.ts';
import { StatusBadge } from '../components/StatusBadge.tsx';

const ORDER = ['checked', 'corroborated', 'excerpt', 'to-check'];

export function SourcesIndex() {
  const [status, setStatus] = useState('all');
  const list = [...index.sources]
    .filter((s) => status === 'all' || s.status === status)
    .sort((a, b) => ORDER.indexOf(a.status) - ORDER.indexOf(b.status) || a.title.localeCompare(b.title));
  return (
    <div class="page narrow">
      <h1 tabindex={-1}>Sources</h1>
      <p class="lede">Everything the atlas cites. Each source says how well it was checked, and that label is never upgraded without the work behind it.</p>
      <dl class="status-legend">
        {ORDER.map((s) => (
          <div><dt><StatusBadge status={s} /></dt><dd>{STATUS_LABEL[s].split(': ')[1]}. {index.stats.statusCount[s] ?? 0} sources.</dd></div>
        ))}
      </dl>
      <fieldset class="filter">
        <legend>Show</legend>
        {['all', ...ORDER].map((s) => (
          <label><input type="radio" name="status" checked={status === s} onChange={() => setStatus(s)} /> {s}</label>
        ))}
      </fieldset>
      <ul class="sources">
        {list.map((s) => (
          <li>
            <a href={`#/sources/${s.key}`}>{s.title}</a> <StatusBadge status={s.status} />
            {s.kind === 'marketing' && <span class="badge badge-marketing">vendor marketing</span>}
            <div class="muted small">{[s.authors?.slice(0, 3).join(', ') + (s.authors && s.authors.length > 3 ? ' and others' : ''), s.publisher, s.year].filter(Boolean).join('. ')}</div>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function SourcePage({ id }: { id: string }) {
  const s = sourceByKey.get(id);
  if (!s) return <div class="page narrow"><h1 tabindex={-1}>Unknown source</h1><p><a href="#/sources">All sources</a></p></div>;
  return (
    <div class="page narrow">
      <p class="eyebrow"><a href="#/sources">Sources</a></p>
      <h1 tabindex={-1}>{s.title}</h1>
      <dl class="facts">
        {s.authors?.length ? <><dt>Authors</dt><dd>{s.authors.join(', ')}</dd></> : null}
        {s.publisher ? <><dt>Publisher</dt><dd>{s.publisher}</dd></> : null}
        {s.year ? <><dt>Year</dt><dd>{s.year}</dd></> : null}
        <dt>Kind</dt><dd>{s.kind}{s.kind === 'marketing' ? ' (vendor marketing: numbers are claims, often peak or best case)' : ''}</dd>
        <dt>Status</dt><dd><StatusBadge status={s.status} /> {STATUS_LABEL[s.status]}</dd>
        {s.accessed ? <><dt>Accessed</dt><dd>{s.accessed}</dd></> : null}
        {s.note ? <><dt>Note</dt><dd>{s.note}</dd></> : null}
        {s.url ? <><dt>Link</dt><dd><a href={s.url} rel="noopener noreferrer">{s.url}</a></dd></> : null}
      </dl>
      <h2>Cited in</h2>
      {s.usedBy.length ? <ul>{s.usedBy.map((p) => <li><a href={routeFor(p)}>{p.title}</a></li>)}</ul> : <p class="muted">Not cited yet.</p>}
    </div>
  );
}
