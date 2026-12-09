import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets } from './ui.tsx';
import { backpropGraph } from './descent-core.ts';

type P = { x: number; w: number; b: number; y: number; lr: number; step: number };
const r = (v: number) => String(Number(v.toPrecision(4)));

export default function Backprop({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const g = backpropGraph(p.x, p.w, p.b, p.y);
  const steps = [
    { phase: 'Forward', what: 'Multiply the input by the weight', eq: `m = w × x = ${r(p.w)} × ${r(p.x)} = ${r(g.m)}` },
    { phase: 'Forward', what: 'Add the bias', eq: `z = m + b = ${r(g.m)} + ${r(p.b)} = ${r(g.z)}` },
    { phase: 'Forward', what: 'Compare with the target', eq: `d = z − y = ${r(g.z)} − ${r(p.y)} = ${r(g.d)}` },
    { phase: 'Forward', what: 'Square it to get the loss', eq: `L = d² = ${r(g.L)}` },
    { phase: 'Backward', what: 'Start at the loss: its slope with respect to itself is 1. Then the square', eq: `∂L/∂d = 2d = ${r(g.dL_dd)}` },
    { phase: 'Backward', what: 'Through the subtraction, whose slope with respect to z is 1', eq: `∂L/∂z = ∂L/∂d × 1 = ${r(g.dL_dz)}` },
    { phase: 'Backward', what: 'Through the addition: both inputs get the same gradient', eq: `∂L/∂b = ${r(g.dL_db)},  ∂L/∂m = ${r(g.dL_dm)}` },
    { phase: 'Backward', what: 'Through the multiplication: each input gets the gradient times the other input', eq: `∂L/∂w = ∂L/∂m × x = ${r(g.dL_dw)},  ∂L/∂x = ∂L/∂m × w = ${r(g.dL_dx)}` },
    { phase: 'Update', what: `Step each weight against its gradient, with learning rate ${p.lr}`, eq: `w ← ${r(p.w)} − ${p.lr} × ${r(g.dL_dw)} = ${r(p.w - p.lr * g.dL_dw)};  b ← ${r(p.b)} − ${p.lr} × ${r(g.dL_db)} = ${r(p.b - p.lr * g.dL_db)}` },
  ];
  const k = Math.min(p.step, steps.length - 1);
  const go = (n: number) => setP({ ...p, step: Math.max(0, Math.min(steps.length - 1, n)) });
  const apply = () => setP({ ...p, w: p.w - p.lr * g.dL_dw, b: p.b - p.lr * g.dL_db, step: 0 });
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const num = (key: 'x' | 'w' | 'b' | 'y', label: string) => (
    <label>{label} <input type="number" step="0.1" value={p[key]} onInput={(e) => setP({ ...p, [key]: +(e.target as HTMLInputElement).value, step: 0 })} /></label>
  );
  return (
    <div class="backprop">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">{num('x', 'Input x')}{num('w', 'Weight w')}{num('b', 'Bias b')}{num('y', 'Target y')}</div>
      <p class="mono small">L = (w × x + b − y)²</p>
      <ol class="bp-steps">
        {steps.map((s, i) => (
          <li class={i === k ? 'current' : i < k ? 'done' : 'todo'} aria-current={i === k ? 'step' : undefined}>
            <span class={`bp-phase bp-${s.phase.toLowerCase()}`}>{s.phase}</span> {s.what}
            {i <= k && <div class="mono">{s.eq}</div>}
          </li>
        ))}
      </ol>
      <div class="stage-nav">
        <button type="button" onClick={() => go(k - 1)} disabled={k === 0}>Previous step</button>
        <button type="button" onClick={() => go(k + 1)} disabled={k === steps.length - 1}>Next step</button>
        <button type="button" onClick={apply} disabled={k !== steps.length - 1}>Apply the update and start again</button>
      </div>
    </div>
  );
}
