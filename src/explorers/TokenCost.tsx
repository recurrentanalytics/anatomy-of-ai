import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Cite, Presets } from './ui.tsx';
import { tokenCost } from './tokencost-core.ts';

const n0 = (x: number) => Math.round(x).toLocaleString('en-GB');
const money = (x: number) => (x >= 10 ? `$${x.toFixed(0)}` : x >= 1 ? `$${x.toFixed(2)}` : `$${x.toFixed(3)}`);
const wh = (x: number) => (x >= 1 ? `${x.toFixed(2)} Wh` : `${x.toPrecision(2)} Wh`);
const formats: [number, string][] = [[2, 'BF16, two bytes'], [1, 'FP8, one byte'], [0.5, 'Four bits, half a byte']];

export default function TokenCost({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<any>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const g = p.gpu;
  const r = tokenCost(p.models[p.model], {
    gpus: p.gpus, memGB: g.memGB.value, bwTBs: g.bwTBs.value, peakTflops: g.peakTflops.value,
    weightBytes: p.weightBytes, kvBytes: p.kvBytes, context: p.context, batch: p.batch,
    pricePerGpuHour: p.price.value, busy: p.busy, gpuKW: (p.serverKW.value / 8) * p.load, pue: p.pue.value, tokensPerAnswer: p.tokensPerAnswer,
  });
  const num = (k: string) => (e: Event) => setP({ ...p, [k]: +(e.target as HTMLSelectElement).value });
  const sel = (k: string, label: string, opts: [number, string][]) => (
    <label>{label}
      <select value={p[k]} onChange={num(k)}>{opts.map(([v, t]) => <option value={v}>{t}</option>)}</select>
    </label>
  );
  const nums = (xs: number[]) => xs.map((x) => [x, x.toLocaleString('en-GB')] as [number, string]);
  const cost = p.mode === 'cost';
  return (
    <div class="serving">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Model
          <select value={p.model} onChange={(e) => setP({ ...p, model: (e.target as HTMLSelectElement).value })}>
            {Object.entries(p.models).map(([id, m]: any) => <option value={id}>{m.label}</option>)}
          </select>
        </label>
        {sel('gpus', 'GPUs', nums([1, 2, 4, 8, 16]))}
        {sel('weightBytes', 'Weights stored as', formats)}
        {sel('batch', 'Conversations at once', nums([1, 4, 16, 64, 128]))}
        {cost ? (
          <label>Share of hours busy: {(p.busy * 100).toFixed(0)}%
            <input type="range" min={0.1} max={1} step={0.05} value={p.busy} onInput={(e) => setP({ ...p, busy: +(e.target as HTMLInputElement).value })} />
          </label>
        ) : (
          sel('tokensPerAnswer', 'Tokens in an answer', nums([100, 500, 2000, 10000]))
        )}
      </div>
      {!r.fits && <p class="warn" role="status">This does not fit in the GPUs' memory, so the figures below could not be achieved.</p>}
      <dl class="stats">
        <div class="stat"><dt>Tokens per second in total, at best</dt><dd>{n0(r.total)}</dd></div>
        {cost ? (
          <>
            <div class="stat"><dt>Rent, at {money(p.price.value)} per GPU-hour <Cite k={p.price.cite} /></dt><dd>{money(r.dollarsPerHour)} an hour</dd></div>
            <div class="stat"><dt>Tokens per hour, counting idle time</dt><dd>{(r.tokensPerHour / 1e6).toPrecision(3)} million</dd></div>
            <div class="stat"><dt>Cost per million tokens</dt><dd>{money(r.perMillion)}</dd></div>
          </>
        ) : (
          <>
            <div class="stat"><dt>Power per GPU: an eighth of {p.serverKW.value} kW <Cite k={p.serverKW.cite} /> at {(p.load * 100).toFixed(0)}% load, PUE {p.pue.value} <Cite k={p.pue.cite} /></dt><dd>{((p.serverKW.value / 8) * p.load * p.pue.value).toFixed(2)} kW</dd></div>
            <div class="stat"><dt>Energy per token</dt><dd>{r.joulesPerToken.toPrecision(2)} J</dd></div>
            <div class="stat"><dt>Energy per answer of {n0(p.tokensPerAnswer)} tokens</dt><dd>{wh(r.whPerAnswer)}</dd></div>
            <div class="stat"><dt>{p.measured.label} <Cite k={p.measured.cite} /></dt><dd>{p.measured.value} Wh</dd></div>
          </>
        )}
      </dl>
    </div>
  );
}
