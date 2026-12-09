import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets } from './ui.tsx';
import { summary, type Resp } from './rlhf-core.ts';

type P = { prompt: string; responses: Resp[]; logBeta: number };

export default function Preference({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const beta = 10 ** p.logBeta;
  const now = summary(p.responses, beta);
  const base = summary(p.responses, 1e6);
  const sweep = Array.from({ length: 121 }, (_, i) => summary(p.responses, 10 ** (1.5 - i * 0.025)));
  const W = 560, H = 220, pad = { l: 40, r: 12, t: 10, b: 32 };
  const kMax = Math.max(...sweep.map((s) => s.kl)) * 1.05 || 1;
  const vs = sweep.flatMap((s) => [s.reward, s.quality]);
  const yLo = Math.min(...vs) - 0.1, yHi = Math.max(...vs) + 0.1;
  const x = (k: number) => pad.l + (k / kMax) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + (1 - (v - yLo) / (yHi - yLo)) * (H - pad.t - pad.b);
  const line = (key: 'reward' | 'quality') => sweep.map((s, i) => `${i ? 'L' : 'M'}${x(s.kl).toFixed(1)},${y(s[key]).toFixed(1)}`).join('');
  return (
    <div class="preference">
      <Presets def={def} active={preset} onPick={pick} />
      <p class="mono small">Prompt: {p.prompt}</p>
      <div class="controls">
        <label>KL penalty β: {beta < 1 ? beta.toFixed(2) : beta.toFixed(1)}
          <input type="range" min={-1.3} max={1.3} step={0.02} value={p.logBeta} onInput={(e) => setP({ ...p, logBeta: +(e.target as HTMLInputElement).value })} />
        </label>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} class="pref-chart" role="img"
        aria-label={`As the model moves further from where it started, the reward model's score keeps rising, while the true quality peaks and then falls. Now: reward ${now.reward.toFixed(2)}, true quality ${now.quality.toFixed(2)}.`}>
        <line x1={pad.l} x2={W - pad.r} y1={y(0)} y2={y(0)} class="grid" />
        <line x1={pad.l} x2={pad.l} y1={pad.t} y2={H - pad.b} class="grid" />
        <text x={(W + pad.l) / 2} y={H - 6} class="tick" text-anchor="middle">distance from the starting model (KL, nats) →</text>
        <path d={line('reward')} class="pref-reward" />
        <path d={line('quality')} class="pref-quality" />
        <circle cx={x(now.kl)} cy={y(now.reward)} r={5} class="pref-reward-pt" />
        <circle cx={x(now.kl)} cy={y(now.quality)} r={5} class="pref-quality-pt" />
        <text x={W - pad.r} y={y(sweep.at(-1)!.reward) - 6} class="tick" text-anchor="end">reward model’s score</text>
        <text x={W - pad.r} y={y(sweep.at(-1)!.quality) + 14} class="tick" text-anchor="end">true quality</text>
      </svg>
      <div class="table-wrap" tabindex={0} role="region" aria-label={`Responses and their probabilities at β ${beta.toFixed(2)}`}>
        <table>
          <thead><tr><th scope="col">Response</th><th scope="col">Starting model</th><th scope="col">Reward model</th><th scope="col">True quality</th><th scope="col">Tuned model</th></tr></thead>
          <tbody>
            {p.responses.map((r, i) => (
              <tr>
                <th scope="row">{r.label}</th>
                <td class="num">{(r.ref * 100).toFixed(0)}%</td>
                <td class="num">{r.reward.toFixed(1)}</td>
                <td class="num">{r.quality.toFixed(1)}</td>
                <td class="num"><span class="wbar" style={{ width: `${now.p[i] * 4}rem` }} />{(now.p[i] * 100).toFixed(0)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <dl class="stats">
        <div class="stat"><dt>Average reward model score: start → now</dt><dd>{base.reward.toFixed(2)} → {now.reward.toFixed(2)}</dd></div>
        <div class="stat"><dt>Average true quality: start → now</dt><dd>{base.quality.toFixed(2)} → {now.quality.toFixed(2)}</dd></div>
        <div class="stat"><dt>Distance moved (KL)</dt><dd>{now.kl.toFixed(2)} nats</dd></div>
      </dl>
    </div>
  );
}
