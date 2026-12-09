import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Cite, Presets } from './ui.tsx';
import { expectedTokens, speedup, opsFactor, bestGamma } from './spec-core.ts';

export default function Speculative({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<any>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const set = (k: string) => (e: Event) => setP({ ...p, [k]: +(e.target as HTMLInputElement).value, ref: null });
  const gammas = Array.from({ length: 12 }, (_, i) => i + 1);
  const best = bestGamma(p.alpha, p.c, 12);
  const top = Math.max(...gammas.map((g) => speedup(p.alpha, g, p.c)), 1);
  return (
    <div class="speculative">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Chance each guess is accepted: {p.alpha.toFixed(2)}
          <input type="range" min={0.3} max={0.95} step={0.01} value={p.alpha} onInput={set('alpha')} />
        </label>
        <label>Tokens drafted per check: {p.gamma}
          <input type="range" min={1} max={12} step={1} value={p.gamma} onInput={set('gamma')} />
        </label>
        <label>Draft run time, as a share of the large model's: {p.c.toFixed(2)}
          <input type="range" min={0} max={0.3} step={0.01} value={p.c} onInput={set('c')} />
        </label>
      </div>
      <ul class="specbars" aria-label="Expected speed-up for each number of drafted tokens">
        {gammas.map((g) => {
          const s = speedup(p.alpha, g, p.c);
          return (
            <li class={g === p.gamma ? 'on' : ''}>
              <span class="k">{g}</span>
              <span class="bar"><span style={{ width: `${(s / top) * 100}%` }} /></span>
              <span class="v">{s.toFixed(2)}×{g === best ? ', best' : ''}</span>
            </li>
          );
        })}
      </ul>
      <p class="small muted">Rows: tokens drafted per check. Bars: expected speed-up over ordinary decoding <Cite k="leviathan2023-speculative" />.</p>
      <dl class="stats">
        <div class="stat"><dt>Tokens produced per run of the large model</dt><dd>{expectedTokens(p.alpha, p.gamma).toFixed(2)}</dd></div>
        <div class="stat"><dt>Expected speed-up</dt><dd>{speedup(p.alpha, p.gamma, p.c).toFixed(2)}×</dd></div>
        <div class="stat"><dt>Arithmetic used, relative to ordinary decoding</dt><dd>{opsFactor(p.alpha, p.gamma, p.c).toFixed(2)}×</dd></div>
        {p.ref && <div class="stat"><dt>{p.ref.label}</dt><dd>{p.ref.value}× <Cite k={p.ref.cite} /></dd></div>}
      </dl>
    </div>
  );
}
