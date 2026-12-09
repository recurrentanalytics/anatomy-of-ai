import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Cite, Presets, fmtCount, fmtSI, fmtSci } from './ui.tsx';
import { isoflop, loss, optimum, tokensFor, type Fit } from './scaling-core.ts';

type Model = { label: string; N: number; D: number; cite: string; left?: boolean };
type P = { fit: Fit & { cite: string }; logC: number; N: number; models: Model[] };

export default function Scaling({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const C = 10 ** p.logC;
  const f = p.fit;
  const curve = isoflop(f, C, 1e8, 1e13);
  const opt = optimum(f, C);
  const D = tokensFor(C, p.N);
  const L = loss(f, p.N, D);

  // chart: x = log10 N from 8 to 13, y = loss
  const W = 560, H = 260, pad = { l: 44, r: 10, t: 10, b: 34 };
  const yLo = 1.7, yHi = 2.8;
  const x = (N: number) => pad.l + ((Math.log10(N) - 8) / 5) * (W - pad.l - pad.r);
  const y = (l: number) => pad.t + (1 - (Math.min(yHi, Math.max(yLo, l)) - yLo) / (yHi - yLo)) * (H - pad.t - pad.b);
  const path = curve.filter((q) => q.L < yHi + 0.2).map((q, i) => `${i ? 'L' : 'M'}${x(q.N).toFixed(1)},${y(q.L).toFixed(1)}`).join('');
  const logN = Math.log10(p.N);
  return (
    <div class="scaling">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Compute budget: {fmtSci(C)} FLOPs
          <input type="range" min={18} max={26} step={0.05} value={p.logC} onInput={(e) => setP({ ...p, logC: +(e.target as HTMLInputElement).value })} />
        </label>
        <label>Model size: {fmtCount(p.N)} parameters
          <input type="range" min={8} max={13} step={0.01} value={logN} onInput={(e) => setP({ ...p, N: 10 ** +(e.target as HTMLInputElement).value })} />
        </label>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} class="scaling-chart" role="img"
        aria-label={`Predicted loss against model size at a budget of ${fmtSci(C)} FLOPs. The lowest loss, ${opt.L.toFixed(3)}, is at about ${fmtCount(opt.N)} parameters.`}>
        {[8, 9, 10, 11, 12, 13].map((e) => <g><line x1={x(10 ** e)} x2={x(10 ** e)} y1={pad.t} y2={H - pad.b} class="grid" /><text x={x(10 ** e)} y={H - pad.b + 14} class="tick" text-anchor="middle">{fmtSI(10 ** e)}</text></g>)}
        {[1.8, 2.0, 2.2, 2.4, 2.6, 2.8].map((l) => <g><line x1={pad.l} x2={W - pad.r} y1={y(l)} y2={y(l)} class="grid" /><text x={pad.l - 6} y={y(l) + 4} class="tick" text-anchor="end">{l.toFixed(1)}</text></g>)}
        <text x={(W + pad.l) / 2} y={H - 4} class="tick" text-anchor="middle">parameters</text>
        <path d={path} class="iso" />
        {p.models.map((m) => <g><circle cx={x(m.N)} cy={y(loss(f, m.N, m.D))} r={3.5} class="model-pt" /><text x={x(m.N) + (m.left ? -5 : 5)} y={y(loss(f, m.N, m.D)) - 5} class="tick" text-anchor={m.left ? 'end' : 'start'}>{m.label}</text></g>)}
        <circle cx={x(opt.N)} cy={y(opt.L)} r={5} class="opt-pt" />
        <circle cx={x(p.N)} cy={y(L)} r={5} class="you-pt" />
      </svg>
      <p class="small muted">Curve: every way of spending this budget, from small models on many tokens (left) to large models on few (right). Green: the lowest point. Gold: your choice. Grey dots: published models at their own budgets.</p>
      <dl class="stats">
        <div class="stat"><dt>Your model: tokens it can be trained on</dt><dd>{fmtCount(D)} ({(D / p.N).toFixed(1)} per parameter)</dd></div>
        <div class="stat"><dt>Your model: predicted loss</dt><dd>{L.toFixed(3)}</dd></div>
        <div class="stat"><dt>Lowest loss for this budget, by the fit</dt><dd>{opt.L.toFixed(3)} at {fmtCount(opt.N)} parameters and {fmtCount(opt.D)} tokens</dd></div>
        <div class="stat"><dt>Irreducible loss E</dt><dd>{f.E} <Cite k={f.cite} /></dd></div>
      </dl>
      <p class="small">Loss = {f.E} + {f.A} / N<sup>{f.alpha}</sup> + {f.B} / D<sup>{f.beta}</sup>, with compute ≈ 6ND <Cite k={f.cite} />.</p>
    </div>
  );
}
