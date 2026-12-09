import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets } from './ui.tsx';
import { attend } from './attention-core.ts';

type Tok = { t: string; k: number[]; q: number[] };
type P = { tokens: Tok[]; at: number; sharp: number; causal: boolean };
const f2 = (x: number) => (x === -Infinity ? 'masked' : x.toFixed(2));

export default function Attention({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const qTok = p.tokens[p.at];
  const q = qTok.q.map((x) => x * p.sharp);
  const { scores, weights } = attend(q, p.tokens.map((t) => t.k), p.at, p.causal);
  const top = weights.map((w, j) => [w, j] as const).filter(([w]) => w > 0.005).sort((a, b) => b[0] - a[0]).slice(0, 3);

  // 2D picture of keys and the query direction
  const S = 220, R = 1.3, sc = (S / 2) / R;
  const X = (x: number) => S / 2 + x * sc, Y = (y: number) => S / 2 - y * sc;
  const qn = Math.hypot(...qTok.q) || 1;
  const qd = qTok.q.map((x) => (x / qn) * 1.1);
  return (
    <div class="attention">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="att-tokens" role="group" aria-label="Choose the token that is looking">
        {p.tokens.map((t, j) => (
          <button type="button" class="att-tok" aria-pressed={j === p.at} onClick={() => setP({ ...p, at: j })}
            style={{ '--w': String(weights[j]) } as any}>{t.t}</button>
        ))}
      </div>
      <p class="small muted">Click a word to make it the one that is looking. Shading shows how much attention it pays to each word.</p>
      <div class="controls">
        <label>Query strength: {p.sharp.toFixed(1)}
          <input type="range" min={0} max={5} step={0.1} value={p.sharp} onInput={(e) => setP({ ...p, sharp: +(e.target as HTMLInputElement).value })} />
        </label>
        <label class="check"><input type="checkbox" checked={p.causal} onChange={(e) => setP({ ...p, causal: (e.target as HTMLInputElement).checked })} /> Hide later words (causal mask)</label>
      </div>
      <div class="att-grid">
        <svg viewBox={`0 0 ${S} ${S}`} width={S} height={S} role="img" aria-label={`Key vectors of each word as arrows, with the query of “${qTok.t}” in gold`}>
          <line x1={0} y1={S / 2} x2={S} y2={S / 2} class="axis" />
          <line x1={S / 2} y1={0} x2={S / 2} y2={S} class="axis" />
          {p.tokens.map((t, j) => (
            <g class={p.causal && j > p.at ? 'att-masked' : ''}>
              <line x1={X(0)} y1={Y(0)} x2={X(t.k[0])} y2={Y(t.k[1])} class="att-key" style={{ opacity: 0.35 + 0.65 * weights[j] }} />
              <text x={X(t.k[0]) + 3} y={Y(t.k[1]) - 3} class="att-label">{t.t}</text>
            </g>
          ))}
          {p.sharp > 0 && <line x1={X(0)} y1={Y(0)} x2={X(qd[0] * Math.min(1, p.sharp))} y2={Y(qd[1] * Math.min(1, p.sharp))} class="att-query" />}
        </svg>
        <div class="table-wrap" tabindex={0} role="region" aria-label={`Attention scores for “${qTok.t}”, query strength ${p.sharp.toFixed(1)}${p.causal ? "" : ", no mask"}`}>
          <table>
            <thead><tr><th scope="col">Word</th><th scope="col">Score q·k/√d</th><th scope="col">Weight</th></tr></thead>
            <tbody>
              {p.tokens.map((t, j) => (
                <tr class={j === p.at ? 'current' : ''}>
                  <th scope="row">{t.t}</th>
                  <td class="num">{f2(scores[j])}</td>
                  <td class="num"><span class="wbar" style={{ width: `${weights[j] * 4}rem` }} />{(weights[j] * 100).toFixed(0)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <p class="att-out">The output for “{qTok.t}” is a weighted average of the words’ value vectors: {top.map(([w, j], i) => <>{i > 0 && ', '}<strong>{(w * 100).toFixed(0)}%</strong> from “{p.tokens[j].t}”</>)}{weights.filter((w) => w > 0.005).length > top.length && ', and a little from the rest'}.</p>
    </div>
  );
}
