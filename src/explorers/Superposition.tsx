import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets } from './ui.tsx';
import { superposition, normalPdf } from './superposition-core.ts';

type P = { dims: number; features: number; active: number; threshold: number };

const W = 560, H = 200, pad = { l: 12, r: 12, t: 12, b: 28 };
const x0 = -1, x1 = 2;
const sx = (x: number) => pad.l + ((x - x0) / (x1 - x0)) * (W - pad.l - pad.r);

function rate(x: number) {
  if (x < 1e-6) return 'under one in a million';
  if (x < 0.001) return `about ${(x * 1e6).toPrecision(2)} in a million`;
  return `${(x * 100).toPrecision(2)}%`;
}
const n0 = (x: number) => Math.round(x).toLocaleString('en-GB');

export default function Superposition({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const r = superposition(p);
  const s = Math.max(r.sigma, 0.02);
  const peak = normalPdf(0, 0, s);
  const sy = (y: number) => H - pad.b - (y / peak) * (H - pad.t - pad.b);
  const pts = (mu: number) => Array.from({ length: 241 }, (_, i) => { const x = x0 + (i / 240) * (x1 - x0); return `${sx(x).toFixed(1)},${sy(normalPdf(x, mu, s)).toFixed(1)}`; });
  const fa = Array.from({ length: 121 }, (_, i) => { const x = p.threshold + (i / 120) * (x1 - p.threshold); return `${sx(x).toFixed(1)},${sy(normalPdf(x, 0, s)).toFixed(1)}`; });
  const logSlider = (k: keyof P, label: string, lo: number, hi: number, fmt: (v: number) => string) => (
    <label>{label}: {fmt(p[k])}
      <input type="range" min={Math.log10(lo)} max={Math.log10(hi)} step={0.01} value={Math.log10(p[k])}
        onInput={(e) => setP({ ...p, [k]: Math.round(10 ** +(e.target as HTMLInputElement).value) })} />
    </label>
  );
  return (
    <div class="superpos">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Dimensions
          <select value={p.dims} onChange={(e) => setP({ ...p, dims: +(e.target as HTMLSelectElement).value })}>
            {[2, 8, 64, 512, 4096].map((d) => <option value={d}>{d.toLocaleString('en-GB')}</option>)}
          </select>
        </label>
        {logSlider('features', 'Features stored', 2, 1e6, n0)}
        {logSlider('active', 'Features active in a typical input', 1, 300, n0)}
        <label>Threshold for reading a feature as present: {p.threshold.toFixed(2)}
          <input type="range" min={0.2} max={0.95} step={0.01} value={p.threshold} onInput={(e) => setP({ ...p, threshold: +(e.target as HTMLInputElement).value })} />
        </label>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} class="super-chart" role="img" aria-label={`Read-out values: inactive features centred on zero, active ones on one, both with spread ${r.sigma.toFixed(2)}; threshold ${p.threshold.toFixed(2)}`}>
        <line x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} stroke="var(--line)" />
        <polygon points={`${sx(p.threshold)},${sy(0)} ${fa.join(' ')} ${sx(x1)},${sy(0)}`} fill="var(--red)" opacity="0.35" />
        <polyline points={pts(0).join(' ')} fill="none" stroke="var(--muted)" stroke-width="2" />
        <polyline points={pts(1).join(' ')} fill="none" stroke="var(--accent)" stroke-width="2" />
        <line x1={sx(p.threshold)} x2={sx(p.threshold)} y1={pad.t} y2={H - pad.b} stroke="var(--amber)" stroke-dasharray="4 3" />
        {[0, 1].map((v) => <text x={sx(v)} y={H - 8} text-anchor="middle" class="tick">{v}</text>)}
      </svg>
      <p class="small muted">Grey: what reading an absent feature gives. Blue: reading a present one. Dashed: the threshold. Red: absent features that read as present.</p>
      <dl class="stats">
        <div class="stat"><dt>Features per dimension</dt><dd>{r.ratio >= 10 ? n0(r.ratio) : r.ratio.toPrecision(2)}</dd></div>
        <div class="stat"><dt>Typical overlap between two features (|cosine|)</dt><dd>{r.meanAbsCos.toPrecision(2)}</dd></div>
        <div class="stat"><dt>Spread of the interference</dt><dd>{r.sigma.toPrecision(2)}</dd></div>
        <div class="stat"><dt>Chance an absent feature reads as present</dt><dd>{rate(r.falseAlarm)}</dd></div>
        <div class="stat"><dt>Chance a present feature is missed</dt><dd>{rate(r.miss)}</dd></div>
        <div class="stat"><dt>False features per input</dt><dd>{r.falsePerInput < 1e-4 ? 'almost none' : r.falsePerInput.toPrecision(2)}</dd></div>
      </dl>
    </div>
  );
}
