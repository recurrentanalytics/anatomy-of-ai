import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Cite, Presets } from './ui.tsx';
import { serve } from './serve-core.ts';

const gb = (b: number) => { const x = b / 1e9; return x >= 100 ? `${Math.round(x).toLocaleString('en-GB')} GB` : `${x.toPrecision(3)} GB`; };
const ms = (s: number) => `${(s * 1e3).toPrecision(3)} ms`;
const n0 = (x: number) => Math.round(x).toLocaleString('en-GB');
const formats: [number, string][] = [[2, 'BF16, two bytes'], [1, 'FP8, one byte'], [0.5, 'Four bits, half a byte']];

export default function Serving({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<any>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const g = p.gpu;
  const r = serve(p.models[p.model], { gpus: p.gpus, memGB: g.memGB.value, bwTBs: g.bwTBs.value, peakTflops: g.peakTflops.value, weightBytes: p.weightBytes, kvBytes: p.kvBytes, context: p.context, batch: p.batch });
  const num = (k: string) => (e: Event) => setP({ ...p, [k]: +(e.target as HTMLSelectElement).value });
  const sel = (k: string, label: string, opts: [number, string][]) => (
    <label>{label}
      <select value={p[k]} onChange={num(k)}>{opts.map(([v, t]) => <option value={v}>{t}</option>)}</select>
    </label>
  );
  const nums = (xs: number[]) => xs.map((x) => [x, x.toLocaleString('en-GB')] as [number, string]);
  const scale = Math.max(r.capacity, r.weights + r.kv);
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
        {sel('kvBytes', 'KV cache stored as', formats.slice(0, 2))}
        {sel('context', 'Tokens in each conversation', nums([1024, 4096, 8192, 32768, 131072]))}
        {sel('batch', 'Conversations at once', nums([1, 4, 16, 64, 128, 256]))}
      </div>
      <div class="membar" role="img" aria-label={`Weights ${gb(r.weights)} and KV cache ${gb(r.kv)} against ${gb(r.capacity)} of GPU memory${r.fits ? '' : ': does not fit'}`}>
        <span style={{ width: `${(r.weights / scale) * 100}%`, background: 'var(--accent)' }} />
        <span style={{ width: `${(r.kv / scale) * 100}%`, background: 'var(--amber)' }} />
      </div>
      <p class="small muted">Blue: weights. Amber: KV cache. Full width: {gb(scale)}{r.fits ? `, of which ${gb(r.capacity)} is GPU memory` : ''}. Each GPU has {g.memGB.value} GB <Cite k={g.memGB.cite} />.</p>
      {!r.fits && <p class="warn" role="status">{r.fitsWeights ? `This does not fit. At most ${n0(r.maxBatch)} conversations of this length fit beside the weights.` : 'The weights alone do not fit in the memory of these GPUs.'}</p>}
      <dl class="stats">
        <div class="stat"><dt>Parameters</dt><dd>{(r.params / 1e9).toFixed(1)} billion</dd></div>
        <div class="stat"><dt>KV cache per conversation</dt><dd>{gb(r.kvPerSeq)}</dd></div>
        <div class="stat"><dt>Most conversations that fit</dt><dd>{r.fitsWeights ? n0(r.maxBatch) : 'none'}</dd></div>
        <div class="stat"><dt>Time per step reading memory, at {g.bwTBs.value} TB/s per GPU <Cite k={g.bwTBs.cite} /></dt><dd>{ms(r.memS)}</dd></div>
        <div class="stat"><dt>Time per step for the arithmetic, at {g.peakTflops.value} TFLOP/s peak per GPU <Cite k={g.peakTflops.cite} /></dt><dd>{ms(r.compS)}</dd></div>
        <div class="stat"><dt>Limited by</dt><dd>{r.bound === 'memory' ? 'memory' : 'arithmetic'}</dd></div>
        <div class="stat"><dt>Tokens per second for each user, at best</dt><dd>{n0(r.perUser)}</dd></div>
        <div class="stat"><dt>Tokens per second in total, at best</dt><dd>{n0(r.total)}</dd></div>
      </dl>
    </div>
  );
}
