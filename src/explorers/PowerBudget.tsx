import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Cite, Presets, fmtCount } from './ui.tsx';
import { powerBudget } from './power-core.ts';

type Cited = { value: number; cite: string };
type P = { gpus: number; serverKW: Cited; load: number; perRack: number; pue: number; pueRefs: { label: string; value: number; cite: string }[]; price: Cited };
const mw = (kw: number) => (kw >= 1000 ? `${(kw / 1000).toPrecision(3)} MW` : `${kw.toPrecision(3)} kW`);

export default function PowerBudget({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [p, setP] = useState<P>(def.presets[presetId].params);
  const pick = (id: string) => { setPreset(id); setP(def.presets[id].params); };
  const r = powerBudget({ gpus: p.gpus, serverKW: p.serverKW.value, load: p.load, perRack: p.perRack, pue: p.pue, centsPerKWh: p.price.value });
  const total = r.facilityKW || 1;
  return (
    <div class="powerbudget">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>GPUs: {p.gpus.toLocaleString('en-GB')}
          <input type="range" min={0.9} max={5.1} step={0.01} value={Math.log10(p.gpus)} onInput={(e) => setP({ ...p, gpus: Math.max(8, Math.round(10 ** +(e.target as HTMLInputElement).value / 8) * 8) })} />
        </label>
        <label>Average draw, share of maximum: {(p.load * 100).toFixed(0)}%
          <input type="range" min={0.3} max={1} step={0.01} value={p.load} onInput={(e) => setP({ ...p, load: +(e.target as HTMLInputElement).value })} />
        </label>
        <label>PUE: {p.pue.toFixed(2)}
          <input type="range" min={1.0} max={2.0} step={0.01} value={p.pue} onInput={(e) => setP({ ...p, pue: +(e.target as HTMLInputElement).value })} />
        </label>
        <label>Servers per rack
          <select value={p.perRack} onChange={(e) => setP({ ...p, perRack: +(e.target as HTMLSelectElement).value })}>
            {[1, 2, 4, 8].map((n) => <option value={n}>{n}</option>)}
          </select>
        </label>
      </div>
      <div class="membar" role="img" aria-label={`Facility power ${mw(r.facilityKW)}: ${mw(r.itKW)} for the servers and ${mw(r.overheadKW)} of overhead`}>
        <span style={{ width: `${(r.itKW / total) * 100}%`, background: 'var(--accent)' }} />
        <span style={{ width: `${(r.overheadKW / total) * 100}%`, background: 'var(--amber)' }} />
      </div>
      <p class="small muted">Blue: power drawn by the servers. Amber: cooling, power conversion, lighting and other overhead.</p>
      <dl class="stats">
        <div class="stat"><dt>Servers of eight GPUs</dt><dd>{r.servers.toLocaleString('en-GB')}</dd></div>
        <div class="stat"><dt>Racks, and power per rack at maximum</dt><dd>{r.racks.toLocaleString('en-GB')} racks at {r.rackKW.toPrecision(3)} kW</dd></div>
        <div class="stat"><dt>Average power of the servers</dt><dd>{mw(r.itKW)}</dd></div>
        <div class="stat"><dt>Average power of the whole facility</dt><dd>{mw(r.facilityKW)}</dd></div>
        <div class="stat"><dt>Energy in a year of continuous use</dt><dd>{fmtCount(r.mwhYear)} MWh</dd></div>
        <div class="stat"><dt>Electricity cost in a year, at {p.price.value} cents per kWh <Cite k={p.price.cite} /></dt><dd>${fmtCount(r.costYear)}</dd></div>
      </dl>
      <p class="small">
        Server maximum {p.serverKW.value} kW <Cite k={p.serverKW.cite} />. PUE for comparison: {p.pueRefs.map((q, i) => <>{i > 0 && '; '}{q.label} {q.value} <Cite k={q.cite} /></>)}.
      </p>
    </div>
  );
}
