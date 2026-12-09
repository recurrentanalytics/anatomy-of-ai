import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets, Cite, fmtSI } from './ui.tsx';
import { trainingMemory, inferenceMemory } from './memory-core.ts';
import type { ModelConfig, Cited } from './registry.ts';

type P = {
  mode: 'train' | 'infer'; model: string; models: Record<string, ModelConfig>; gpuGB: Cited;
  seq: number; microBatch: number; recompute: boolean; weightBytes: number; context: number; batch: number; kvBytes: number;
  sources: { optimiser: string; activations: string };
};
const COLORS = ['#8fb8de', '#d8b26e', '#c8a6e8', '#86c79a', '#ee9a9a'];

export default function MemoryCalc({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const set = (patch: Partial<P>) => setP({ ...p, ...patch });
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const cfg = p.models[p.model];
  let parts: { label: string; bytes: number; cite: string }[];
  if (p.mode === 'train') {
    const m = trainingMemory(cfg, { seq: p.seq, microBatch: p.microBatch, optimiserBytesPerParam: 12, weightBytes: 2, gradBytes: 2, recompute: p.recompute });
    parts = [
      { label: 'Weights, BF16 (2 bytes each)', bytes: m.weights, cite: p.sources.optimiser },
      { label: 'Gradients, BF16 (2 bytes each)', bytes: m.grads, cite: p.sources.optimiser },
      { label: 'Optimiser state: FP32 master weights, momentum, variance (12 bytes each)', bytes: m.optimiser, cite: p.sources.optimiser },
      { label: p.recompute ? 'Activations, with full recomputation' : 'Activations, all stored', bytes: m.activations, cite: p.sources.activations },
    ];
  } else {
    const m = inferenceMemory(cfg, p.weightBytes, p.context, p.batch, p.kvBytes);
    parts = [
      { label: `Weights (${p.weightBytes} bytes each)`, bytes: m.weights, cite: 'derived' },
      { label: `KV cache (${p.context.toLocaleString('en-GB')} tokens × ${p.batch} sequences)`, bytes: m.kv, cite: 'derived' },
    ];
  }
  const total = parts.reduce((s, x) => s + x.bytes, 0);
  const gpuBytes = p.gpuGB.value * 1e9;
  const gpus = Math.ceil(total / gpuBytes);
  const num = (label: string, key: keyof P, min: number, max: number) => (
    <label>{label} <input type="number" min={min} max={max} value={p[key] as number} onInput={(e) => set({ [key]: Math.max(min, Math.min(max, +(e.target as HTMLInputElement).value || min)) } as Partial<P>)} /></label>
  );
  return (
    <div class="memcalc">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Mode
          <select value={p.mode} onChange={(e) => set({ mode: (e.target as HTMLSelectElement).value as P['mode'] })}><option value="train">Training</option><option value="infer">Inference</option></select>
        </label>
        <label>Model
          <select value={p.model} onChange={(e) => set({ model: (e.target as HTMLSelectElement).value })}>{Object.entries(p.models).map(([id, m]) => <option value={id}>{m.label}</option>)}</select>
        </label>
        {p.mode === 'train' ? (<>
          {num('Sequence length', 'seq', 1, 131072)}
          {num('Sequences per GPU (micro-batch)', 'microBatch', 1, 64)}
          <label class="check"><input type="checkbox" checked={p.recompute} onChange={(e) => set({ recompute: (e.target as HTMLInputElement).checked })} /> Recompute activations</label>
        </>) : (<>
          <label>Weight precision
            <select value={p.weightBytes} onChange={(e) => set({ weightBytes: +(e.target as HTMLSelectElement).value })}><option value={4}>FP32</option><option value={2}>BF16</option><option value={1}>FP8 or INT8</option><option value={0.5}>INT4</option></select>
          </label>
          {num('Context per sequence (tokens)', 'context', 1, 1000000)}
          {num('Sequences served together', 'batch', 1, 4096)}
        </>)}
      </div>
      <div class="membar" role="img" aria-label={`Total ${fmtSI(total, 'B')}`}>
        {parts.map((x, i) => <span style={{ width: `${(x.bytes / total) * 100}%`, background: COLORS[i] }} />)}
      </div>
      <div class="table-wrap" tabindex={0} role="region" aria-label={`Memory breakdown: ${cfg.label}, ${p.mode === "train" ? "training" : "inference"}${p.mode === "train" && p.recompute ? " with recomputation" : ""}`}>
        <table>
          <tbody>
            {parts.map((x, i) => <tr><td><span class="swatch" style={{ background: COLORS[i] }} /> {x.label}</td><td class="num">{fmtSI(x.bytes, 'B')}</td><td><Cite k={x.cite} /></td></tr>)}
            <tr class="total"><th scope="row">Total</th><td class="num"><strong>{fmtSI(total, 'B')}</strong></td><td /></tr>
            <tr><td>GPUs of {p.gpuGB.value} GB needed just to hold this, at best</td><td class="num"><strong>{gpus}</strong></td><td><Cite k={p.gpuGB.cite} /></td></tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
