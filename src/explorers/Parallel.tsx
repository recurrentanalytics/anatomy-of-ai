import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Cite, Presets } from './ui.tsx';
import { plan, type Shard } from './parallel-core.ts';

type Cited = { value: number; cite: string };
type P = {
  model: { label: string; params: Cited };
  seqs: Cited; seqLen: Cited; bytesPerElement: number; link: Cited; tflops: Cited; hbm: Cited;
  gpus: number; tp: number; pp: number; v: number; shard: Shard;
};

const shardLabels: Record<Shard, string> = {
  none: 'None: every copy holds everything',
  'os+g': 'Optimizer state and gradients',
  full: 'Everything, weights included',
};
const pct = (x: number) => `${(x * 100).toFixed(x < 0.1 ? 1 : 0)}%`;
const gb = (x: number) => (x >= 100 ? `${Math.round(x).toLocaleString('en-GB')} GB` : `${x.toPrecision(3)} GB`);
const sec = (x: number) => (x >= 10 ? `${x.toFixed(0)} s` : `${x.toPrecision(2)} s`);

export default function Parallel({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const r = plan({
    params: p.model.params.value, gpus: p.gpus, tp: p.tp, pp: p.pp, v: p.v, shard: p.shard,
    seqs: p.seqs.value, bytesPerElement: p.bytesPerElement, linkGBs: p.link.value,
    tflops: p.tflops.value, tokens: p.seqs.value * p.seqLen.value,
  });
  const set = (k: keyof P) => (e: Event) => {
    const t = e.target as HTMLSelectElement;
    setP({ ...p, [k]: k === 'shard' ? t.value : +t.value });
  };
  const fits = r.memGB <= p.hbm.value;
  const sel = (k: keyof P, label: string, opts: number[]) => (
    <label>{label}
      <select value={p[k] as number} onChange={set(k)}>{opts.map((n) => <option value={n}>{n.toLocaleString('en-GB')}</option>)}</select>
    </label>
  );
  return (
    <div class="parallel">
      <Presets def={def} active={preset} onPick={pick} />
      <p class="small muted">Model: {p.model.label}, {p.model.params.value / 1e9} billion parameters <Cite k={p.model.params.cite} />. Batch: {p.seqs.value.toLocaleString('en-GB')} sequences <Cite k={p.seqs.cite} /> of {p.seqLen.value.toLocaleString('en-GB')} tokens <Cite k={p.seqLen.cite} />.</p>
      <div class="controls">
        {sel('gpus', 'GPUs', [256, 512, 1024, 2048, 4096, 8192, 16384])}
        {sel('tp', 'Tensor parallel: GPUs sharing each layer', [1, 2, 4, 8, 16])}
        {sel('pp', 'Pipeline parallel: stages', [1, 2, 4, 8, 16, 32])}
        {sel('v', 'Stages per GPU (interleaving)', [1, 2, 4])}
        <label>Sharding across data-parallel copies
          <select value={p.shard} onChange={set('shard')}>{(Object.keys(shardLabels) as Shard[]).map((k) => <option value={k}>{shardLabels[k]}</option>)}</select>
        </label>
      </div>
      {!r.ok ? (
        <p class="warn" role="status">{r.problem}</p>
      ) : (
        <>
          <div class="membar" role="img" aria-label={`Model state per GPU ${gb(r.memGB)} of ${p.hbm.value} GB`}>
            <span style={{ width: `${Math.min(1, r.memGB / p.hbm.value) * 100}%`, background: fits ? 'var(--accent)' : 'var(--amber)' }} />
          </div>
          <p class="small muted">Bar: weights, gradients and optimizer state per GPU, against {p.hbm.value} GB of memory <Cite k={p.hbm.cite} />.{fits ? '' : ' It does not fit.'}</p>
          <dl class="stats">
            <div class="stat"><dt>Data-parallel copies</dt><dd>{r.dp.toLocaleString('en-GB')}</dd></div>
            <div class="stat"><dt>Model state per GPU</dt><dd>{gb(r.memGB)}{fits ? '' : ', too much'}</dd></div>
            <div class="stat"><dt>Micro-batches per pipeline</dt><dd>{r.micro.toLocaleString('en-GB')}</dd></div>
            <div class="stat"><dt>Pipeline bubble, as a share of useful time</dt><dd>{p.pp > 1 ? pct(r.bubble) : 'none, no pipeline'}</dd></div>
            <div class="stat"><dt>Data-parallel traffic per GPU per step</dt><dd>{r.trafficGB > 0 ? gb(r.trafficGB) : 'none'}</dd></div>
            <div class="stat"><dt>That traffic at {p.link.value} GB/s <Cite k={p.link.cite} /></dt><dd>{r.trafficGB > 0 ? sec(r.commS) : 'none'}</dd></div>
            <div class="stat"><dt>Compute per step at {p.tflops.value} TFLOP/s per GPU <Cite k={p.tflops.cite} /></dt><dd>{sec(r.computeS)}</dd></div>
          </dl>
          {r.crossesServer && <p class="warn" role="status">The tensor-parallel group is larger than a server of eight GPUs, so its exchanges, several per layer, cross the network instead of NVLink.</p>}
        </>
      )}
    </div>
  );
}
