import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets } from './ui.tsx';
import { drawMany, nucleus, withTemperature } from './attention-core.ts';

type P = { prompt: string; words: string[]; logits: number[]; T: number; topP: number; draws: number };

export default function Sampling({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const [seed, setSeed] = useState(1);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); setSeed(1); };
  const base = withTemperature(p.logits, p.T);
  const nuc = nucleus(base, p.topP);
  const counts = drawMany(nuc.probs, p.draws, seed);
  const keptN = nuc.kept.filter(Boolean).length;
  const order = p.words.map((_, i) => i).sort((a, b) => p.logits[b] - p.logits[a]);
  return (
    <div class="sampling">
      <Presets def={def} active={preset} onPick={pick} />
      <p class="mono">{p.prompt} <span class="muted">…</span></p>
      <div class="controls">
        <label>Temperature: {p.T.toFixed(2)}
          <input type="range" min={0.05} max={2} step={0.05} value={p.T} onInput={(e) => setP({ ...p, T: +(e.target as HTMLInputElement).value })} />
        </label>
        <label>Top-p: {p.topP.toFixed(2)}
          <input type="range" min={0.05} max={1} step={0.05} value={p.topP} onInput={(e) => setP({ ...p, topP: +(e.target as HTMLInputElement).value })} />
        </label>
      </div>
      <div class="table-wrap" tabindex={0} role="region" aria-label={`Next-token probabilities at temperature ${p.T.toFixed(2)} and top-p ${p.topP.toFixed(2)}`}>
        <table class="sample-table">
          <thead><tr><th scope="col">Next word</th><th scope="col">Logit</th><th scope="col">After temperature</th><th scope="col">After top-p</th><th scope="col">Picked in {p.draws} draws</th></tr></thead>
          <tbody>
            {order.map((i) => (
              <tr class={nuc.kept[i] ? '' : 'dropped'}>
                <th scope="row">{p.words[i]}</th>
                <td class="num">{p.logits[i].toFixed(1)}</td>
                <td class="num"><span class="wbar" style={{ width: `${base[i] * 4}rem` }} />{(base[i] * 100).toFixed(1)}%</td>
                <td class="num">{nuc.kept[i] ? `${(nuc.probs[i] * 100).toFixed(1)}%` : 'cut'}</td>
                <td class="num">{counts[i]}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div class="stage-nav">
        <button type="button" onClick={() => setSeed(seed + 1)}>Draw again</button>
        <span class="small muted">Top-p keeps {keptN} of {p.words.length} words.</span>
      </div>
    </div>
  );
}
