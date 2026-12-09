// Small shared pieces for explorers.
import type { ComponentChildren } from 'preact';

export const html = (s?: string) => ({ __html: s ?? '' });

export function Presets({ def, active, onPick }: { def: Record<string, any>; active: string; onPick: (id: string) => void }) {
  return (
    <div class="presets" role="group" aria-label="Presets">
      {Object.entries(def.presets as Record<string, { label: string }>).map(([id, p]) => (
        <button type="button" class="preset" aria-pressed={active === id} onClick={() => onPick(id)}>{p.label}</button>
      ))}
    </div>
  );
}

/** Link to a source or a marker for a calculation or assumption. */
export function Cite({ k }: { k: string }) {
  if (k === 'derived') return <span class="cite cite-derived" title="Calculated in the text">calc</span>;
  if (k === 'assume') return <span class="cite cite-assume" title="Illustrative assumption">assumed</span>;
  return <a class="cite" href={`#/sources/${k}`} title={`Source: ${k}`}>{k}</a>;
}

export function Stat({ label, children, cite }: { label: string; children: ComponentChildren; cite?: string }) {
  return (
    <div class="stat">
      <dt>{label}</dt>
      <dd>{children}{cite && <> <Cite k={cite} /></>}</dd>
    </div>
  );
}

export function fmtSI(x: number, unit = '', digits = 3): string {
  if (!isFinite(x)) return String(x);
  const pre: [number, string][] = [[1e24, 'Y'], [1e21, 'Z'], [1e18, 'E'], [1e15, 'P'], [1e12, 'T'], [1e9, 'G'], [1e6, 'M'], [1e3, 'k']];
  for (const [v, p] of pre) if (Math.abs(x) >= v) return `${(x / v).toPrecision(digits).replace(/\.?0+$/, '')} ${p}${unit}`;
  return `${Number(x.toPrecision(digits))} ${unit}`.trim();
}

export function fmtSci(x: number, digits = 3): string {
  if (x === 0) return '0';
  const e = Math.floor(Math.log10(Math.abs(x)));
  if (e >= -3 && e < 6) return Number(x.toPrecision(digits)).toLocaleString('en-GB', { maximumSignificantDigits: digits });
  return `${(x / 10 ** e).toPrecision(digits).replace(/\.?0+$/, '')} × 10^${e}`;
}
