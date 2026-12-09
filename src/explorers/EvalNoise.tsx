import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets } from './ui.tsx';
import { flipChance, se } from './evalnoise-core.ts';

type P = { n: number; pa: number; pb: number; rho: number };
const pct = (x: number, d = 1) => `${(x * 100).toFixed(d)}%`;
const pts = (x: number) => `${(x * 100).toFixed(1)} points`;

export default function EvalNoise({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const sa = se(p.pa, p.n), sb = se(p.pb, p.n);
  const flip = flipChance(p.pa, p.pb, p.n, p.rho);
  const W = 560, H = 170, pad = { l: 10, r: 10, t: 10, b: 28 };
  const mid = (p.pa + p.pb) / 2, span = Math.max(0.05, 4.5 * Math.max(sa, sb) + Math.abs(p.pb - p.pa) / 2);
  const lo = mid - span, hi = mid + span;
  const x = (v: number) => pad.l + ((v - lo) / (hi - lo)) * (W - pad.l - pad.r);
  const dens = (m: number, s: number, v: number) => Math.exp(-((v - m) ** 2) / (2 * s * s)) / s;
  const peak = Math.max(dens(p.pa, sa, p.pa), dens(p.pb, sb, p.pb));
  const y = (d: number) => H - pad.b - (d / peak) * (H - pad.t - pad.b);
  const curve = (m: number, s: number) => Array.from({ length: 161 }, (_, i) => { const v = lo + ((hi - lo) * i) / 160; return `${i ? 'L' : 'M'}${x(v).toFixed(1)},${y(dens(m, s, v)).toFixed(1)}`; }).join('');
  const ticks = Array.from({ length: 5 }, (_, i) => lo + ((hi - lo) * (i + 0.5)) / 5);
  const slider = (key: keyof P, label: string, min: number, max: number, step: number, show: string) => (
    <label>{label}: {show}
      <input type="range" min={min} max={max} step={step} value={key === 'n' ? Math.log10(p.n) : p[key]}
        onInput={(e) => { const v = +(e.target as HTMLInputElement).value; setP({ ...p, [key]: key === 'n' ? Math.round(10 ** v) : v }); }} />
    </label>
  );
  return (
    <div class="evalnoise">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        {slider('n', 'Questions in the test', 1.5, 4.3, 0.01, p.n.toLocaleString('en-GB'))}
        {slider('pa', 'Model A true accuracy', 0.05, 0.95, 0.005, pct(p.pa))}
        {slider('pb', 'Model B true accuracy', 0.05, 0.95, 0.005, pct(p.pb))}
        {slider('rho', 'How alike their mistakes are', 0, 0.9, 0.05, p.rho.toFixed(2))}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} class="noise-chart" role="img"
        aria-label={`Spread of measured scores: model A around ${pct(p.pa)} give or take ${pts(1.96 * sa)}, model B around ${pct(p.pb)} give or take ${pts(1.96 * sb)}.`}>
        <line x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} class="grid" />
        {ticks.map((t) => <text x={x(t)} y={H - 8} class="tick" text-anchor="middle">{pct(t)}</text>)}
        <path d={curve(p.pa, sa)} class="noise-a" />
        <path d={curve(p.pb, sb)} class="noise-b" />
        <text x={x(p.pa)} y={y(dens(p.pa, sa, p.pa)) - 2} class="tick" text-anchor="middle">A</text>
        <text x={x(p.pb)} y={y(dens(p.pb, sb, p.pb)) - 2} class="tick" text-anchor="middle">B</text>
      </svg>
      <p class="small muted">Each curve shows the scores a model would get if the test were redrawn from the same kind of questions. Overlap means the test cannot reliably tell the models apart.</p>
      <dl class="stats">
        <div class="stat"><dt>Model A: measured score, 95% range</dt><dd>{pct(p.pa)} ± {pts(1.96 * sa)}</dd></div>
        <div class="stat"><dt>Model B: measured score, 95% range</dt><dd>{pct(p.pb)} ± {pts(1.96 * sb)}</dd></div>
        <div class="stat"><dt>Difference, 95% range</dt><dd>{pts(p.pb - p.pa)} ± {pts(1.96 * flip.sd)}</dd></div>
        <div class="stat"><dt>Chance the weaker model scores higher</dt><dd>{pct(flip.p, 1)}</dd></div>
      </dl>
    </div>
  );
}
