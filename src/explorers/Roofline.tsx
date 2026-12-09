import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Cite, Presets, fmtSI } from './ui.tsx';
import { elementwise, matmul, roofline } from './roofline-core.ts';

type Cited = { value: number; cite: string };
type Fmt = { label: string; bytes: number; peakTflops: Cited };
type P = { gpu: { label: string; bandwidthTBs: Cited; formats: Record<string, Fmt> }; op: 'matmul' | 'elementwise'; M: number; N: number; K: number; fmt: string };
const POW = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384];
const fmtT = (s: number) => (s < 1e-3 ? `${(s * 1e6).toPrecision(3)} µs` : `${(s * 1e3).toPrecision(3)} ms`);

export default function Roofline({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const f = p.gpu.formats[p.fmt];
  const peak = f.peakTflops.value * 1e12, bw = p.gpu.bandwidthTBs.value * 1e12;
  const op = p.op === 'matmul' ? matmul(p.M, p.N, p.K, f.bytes) : elementwise(p.M * p.N, f.bytes);
  const r = roofline(op, peak, bw);

  const W = 560, H = 240, pad = { l: 52, r: 26, t: 12, b: 34 };
  const xLo = -2, xHi = 4, yLo = 11, yHi = 16; // log10 FLOP/byte, log10 FLOP/s
  const x = (I: number) => pad.l + ((Math.log10(I) - xLo) / (xHi - xLo)) * (W - pad.l - pad.r);
  const y = (v: number) => pad.t + (1 - (Math.log10(v) - yLo) / (yHi - yLo)) * (H - pad.t - pad.b);
  const roof = `M${x(10 ** xLo)},${y(bw * 10 ** xLo)} L${x(r.ridge)},${y(peak)} L${x(10 ** xHi)},${y(peak)}`;
  const sel = (key: 'M' | 'N' | 'K', label: string) => (
    <label>{label}
      <select value={p[key]} onChange={(e) => setP({ ...p, [key]: +(e.target as HTMLSelectElement).value })}>
        {POW.map((v) => <option value={v}>{v.toLocaleString('en-GB')}</option>)}
      </select>
    </label>
  );
  return (
    <div class="roofline">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Operation
          <select value={p.op} onChange={(e) => setP({ ...p, op: (e.target as HTMLSelectElement).value as P['op'] })}>
            <option value="matmul">Matrix multiply</option><option value="elementwise">Add two arrays</option>
          </select>
        </label>
        <label>Number format
          <select value={p.fmt} onChange={(e) => setP({ ...p, fmt: (e.target as HTMLSelectElement).value })}>
            {Object.entries(p.gpu.formats).map(([k, v]) => <option value={k}>{v.label}</option>)}
          </select>
        </label>
        {sel('M', p.op === 'matmul' ? 'Rows M (tokens in the batch)' : 'Rows')}
        {sel('N', p.op === 'matmul' ? 'Columns N (outputs)' : 'Columns')}
        {p.op === 'matmul' && sel('K', 'Inner size K (inputs)')}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} class="roof-chart" role="img"
        aria-label={`Roofline for ${p.gpu.label}. This operation does ${r.I.toPrecision(3)} FLOPs per byte and is ${r.bound}-bound, reaching at most ${(r.fraction * 100).toPrecision(3)}% of peak.`}>
        {[-2, -1, 0, 1, 2, 3, 4].map((e) => <g><line x1={x(10 ** e)} x2={x(10 ** e)} y1={pad.t} y2={H - pad.b} class="grid" /><text x={x(10 ** e)} y={H - pad.b + 14} class="tick" text-anchor="middle">{10 ** e >= 1 ? (10 ** e).toLocaleString('en-GB') : String(10 ** e)}</text></g>)}
        {[11, 12, 13, 14, 15, 16].map((e) => <g><line x1={pad.l} x2={W - pad.r} y1={y(10 ** e)} y2={y(10 ** e)} class="grid" /><text x={pad.l - 6} y={y(10 ** e) + 4} class="tick" text-anchor="end">{fmtSI(10 ** e)}</text></g>)}
        <text x={(W + pad.l) / 2} y={H - 4} class="tick" text-anchor="middle">FLOPs per byte moved (arithmetic intensity)</text>
        <path d={roof} class="roof" />
        <line x1={x(r.ridge)} x2={x(r.ridge)} y1={y(peak)} y2={H - pad.b} class="ridge" />
        <circle cx={x(Math.min(10 ** xHi, Math.max(10 ** xLo, r.I)))} cy={y(r.attainable)} r={6} class={`roof-pt roof-${r.bound}`} />
      </svg>
      <p class="small muted">Left of the dashed line, speed is limited by memory bandwidth (the sloped roof). Right of it, by arithmetic (the flat roof). Vertical axis: FLOPs per second.</p>
      <dl class="stats">
        <div class="stat"><dt>Arithmetic</dt><dd>{fmtSI(op.flops, 'FLOP')}</dd></div>
        <div class="stat"><dt>Memory traffic</dt><dd>{fmtSI(op.bytes, 'B')}</dd></div>
        <div class="stat"><dt>Arithmetic intensity</dt><dd>{r.I.toPrecision(3)} FLOPs per byte</dd></div>
        <div class="stat"><dt>Ridge point of this GPU</dt><dd>{r.ridge.toPrecision(3)} FLOPs per byte</dd></div>
        <div class="stat"><dt>Limited by</dt><dd>{r.bound === 'memory' ? 'memory bandwidth' : 'arithmetic'}</dd></div>
        <div class="stat"><dt>Fastest possible time</dt><dd>{fmtT(r.t)}</dd></div>
        <div class="stat"><dt>Best possible share of peak</dt><dd>{(r.fraction * 100).toPrecision(3)}%</dd></div>
      </dl>
      <p class="small">{p.gpu.label}: {f.label} peak {f.peakTflops.value} TFLOPS <Cite k={f.peakTflops.cite} />, memory bandwidth {p.gpu.bandwidthTBs.value} TB/s <Cite k={p.gpu.bandwidthTBs.cite} />.</p>
    </div>
  );
}
