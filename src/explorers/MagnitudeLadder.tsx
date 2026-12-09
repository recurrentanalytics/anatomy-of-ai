import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets, Cite, html } from './ui.tsx';

type Item = { label: string; labelHtml?: string; value: number; cite: string; note?: string; noteHtml?: string };

function sci(v: number) {
  const e = Math.floor(Math.log10(v));
  const m = v / 10 ** e;
  if (e >= 0 && e < 4) return <>{Number(v.toPrecision(4)).toLocaleString('en-GB')}</>;
  return <>{Number(m.toPrecision(3))} × 10<sup>{e}</sup></>;
}

export default function MagnitudeLadder({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const params = def.presets[preset].params;
  const [cat, setCat] = useState<string>(params.category);
  const pick = (id: string) => { setPreset(id); setCat(def.presets[id].params.category); };
  const c = params.categories[cat] as { title: string; unit: string; items: Item[] };
  const items = [...c.items].sort((a, b) => a.value - b.value);
  const lo = Math.floor(Math.log10(items[0].value));
  const hi = Math.ceil(Math.log10(items[items.length - 1].value)) || lo + 1;
  const W = 640, padL = 12, padR = 12;
  const xOf = (v: number) => padL + ((Math.log10(v) - lo) / Math.max(1, hi - lo)) * (W - padL - padR);
  const ticks = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i);
  const step = Math.ceil(ticks.length / 9);
  const rowH = 26;
  const H = 34 + items.length * rowH;
  return (
    <div class="ladder">
      <Presets def={def} active={preset} onPick={pick} />
      <p class="muted small">Unit: {c.unit}. Each gridline is ten times the one to its left.</p>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${c.title} on a logarithmic scale; the same figures are listed in the table below`} class="ladder-svg">
        {ticks.map((t, i) => (
          <g>
            <line x1={xOf(10 ** t)} x2={xOf(10 ** t)} y1={18} y2={H} class="grid" />
            {i % step === 0 && <text x={xOf(10 ** t)} y={12} class="tick" text-anchor="middle">10^{t}</text>}
          </g>
        ))}
        {items.map((it, i) => {
          const x = xOf(it.value);
          const y = 34 + i * rowH;
          const right = x > W * 0.6;
          return (
            <g>
              <circle cx={x} cy={y} r={5} class="dot" />
              <text x={right ? x - 10 : x + 10} y={y + 4} text-anchor={right ? 'end' : 'start'} class="lbl">{it.label.replace(/\s*\[@[^\]]+\]/g, '')}</text>
            </g>
          );
        })}
      </svg>
      <div class="table-wrap" tabindex={0} role="region" aria-label={`${c.title} figures`}>
        <table>
          <thead><tr><th scope="col">What</th><th scope="col">Amount</th><th scope="col">Source</th></tr></thead>
          <tbody>
            {items.map((it) => (
              <tr>
                <td><span dangerouslySetInnerHTML={html(it.labelHtml ?? it.label)} />{it.note && <div class="muted small" dangerouslySetInnerHTML={html(it.noteHtml ?? it.note)} />}</td>
                <td class="num">{sci(it.value)}</td>
                <td><Cite k={it.cite} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
