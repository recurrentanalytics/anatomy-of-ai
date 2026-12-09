import { useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets, Cite, Stat, fmtSI } from './ui.tsx';
import { modelStats, flopsPerToken, decodeStep } from './journey-core.ts';
import type { JourneyParams } from './registry.ts';

const n = (x: number) => Math.round(x).toLocaleString('en-GB');
const bytes = (b: number) => fmtSI(b, 'B');
const time = (s: number) => (s >= 1 ? `${s.toPrecision(3)} s` : s >= 1e-3 ? `${(s * 1e3).toPrecision(3)} ms` : `${(s * 1e6).toPrecision(3)} µs`);

export default function TokenJourney({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const base = def.presets[preset].params as JourneyParams;
  const [model, setModel] = useState(base.model);
  const [context, setContext] = useState(base.context);
  const [batch, setBatch] = useState(base.batch);
  const [stage, setStage] = useState(base.stage);
  const pick = (id: string) => {
    const p = def.presets[id].params as JourneyParams;
    setPreset(id); setModel(p.model); setContext(p.context); setBatch(p.batch); setStage(p.stage);
  };
  const cfg = base.models[model];
  const s = modelStats(cfg);
  const f = flopsPerToken(cfg, context);
  const g = base.gpu;
  const step = decodeStep(cfg, context, batch, g.bandwidthTBs.value * 1e12);
  const memNeeded = step.weightBytes + step.kvBytes;
  const fits = memNeeded <= g.memoryGB.value * 1e9;
  const idx = base.stages.findIndex((x) => x.id === stage);
  const st = base.stages[idx];
  const L3 = cfg.layers.cite;
  const H = g.memoryGB.cite;

  const panels: Record<string, preact.ComponentChildren> = {
    tokens: (
      <dl class="stats">
        <Stat label="Vocabulary: possible tokens" cite={cfg.vocab.cite}>{n(s.V)}</Stat>
        <Stat label="Context in this example (tokens)" cite="assume">{n(context)}</Stat>
      </dl>
    ),
    embed: (
      <dl class="stats">
        <Stat label="Numbers per token vector" cite={cfg.dModel.cite}>{n(s.d)}</Stat>
        <Stat label="Embedding table (rows × columns)" cite="derived">{n(s.V)} × {n(s.d)} = {fmtSI(s.embed)} numbers</Stat>
        <Stat label="Its size in BF16" cite="derived">{bytes(s.embed * 2)}</Stat>
      </dl>
    ),
    layers: (
      <dl class="stats">
        <Stat label="Layers" cite={L3}>{s.L}</Stat>
        <Stat label="Attention weights per layer" cite="derived">{fmtSI(s.attnQO + s.attnKV)}</Stat>
        <Stat label="Feed-forward weights per layer (three matrices)" cite="derived">{fmtSI(s.mlp)}</Stat>
        <Stat label="All parameters, including both embedding matrices" cite="derived">{fmtSI(s.params)}</Stat>
        <Stat label="Arithmetic for one new token (forward pass)" cite="derived">{fmtSI(f.total, 'FLOP')}</Stat>
      </dl>
    ),
    sample: (
      <dl class="stats">
        <Stat label="Scores computed for the next token" cite={cfg.vocab.cite}>{n(s.V)}</Stat>
        <Stat label="Tokens actually chosen" cite="derived">1</Stat>
      </dl>
    ),
    kv: (
      <dl class="stats">
        <Stat label="KV cache per token: 2 × layers × KV heads × head size × 2 bytes" cite="derived">2 × {s.L} × {s.kv} × {s.headDim} × 2 = {n(s.kvBytesPerToken)} bytes</Stat>
        <Stat label={`KV cache for ${n(context)} tokens × ${batch} ${batch === 1 ? 'user' : 'users'}`} cite="derived">{bytes(step.kvBytes)}</Stat>
        <Stat label="Weights, for comparison" cite="derived">{bytes(step.weightBytes)}</Stat>
      </dl>
    ),
    gpu: (
      <dl class="stats">
        <Stat label={`${g.label} memory`} cite={H}>{g.memoryGB.value} GB</Stat>
        <Stat label="Memory needed: weights plus KV cache" cite="derived">{bytes(memNeeded)} {fits ? '(fits)' : '(does not fit on one GPU)'}</Stat>
        <Stat label={`${g.label} memory bandwidth`} cite={g.bandwidthTBs.cite}>{g.bandwidthTBs.value} TB/s</Stat>
        <Stat label="Shortest possible time per decoding step" cite="derived">{time(step.seconds)}</Stat>
        <Stat label="Tokens per second for each user, at best" cite="derived">{step.tokensPerSecondPerUser.toPrecision(3)}</Stat>
        <Stat label="Tokens per second for all users together, at best" cite="derived">{step.tokensPerSecondTotal.toPrecision(3)}</Stat>
      </dl>
    ),
    power: (
      <dl class="stats">
        <Stat label={`${g.label} maximum power`} cite={g.tdpW.cite}>{g.tdpW.value} W</Stat>
        <Stat label="Energy per token if the GPU ran at full power for one step, shared by the batch" cite="derived">{(g.tdpW.value * step.seconds / batch).toPrecision(3)} J</Stat>
      </dl>
    ),
  };

  return (
    <div class="journey">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Model
          <select value={model} onChange={(e) => setModel((e.target as HTMLSelectElement).value)}>
            {Object.entries(base.models).map(([id, m]) => <option value={id}>{m.label}</option>)}
          </select>
        </label>
        <label>Context (tokens) <input type="number" min={1} max={128000} value={context} onInput={(e) => setContext(Math.max(1, Number((e.target as HTMLInputElement).value) || 1))} /></label>
        <label>Users served together <input type="number" min={1} max={1024} value={batch} onInput={(e) => setBatch(Math.max(1, Number((e.target as HTMLInputElement).value) || 1))} /></label>
      </div>
      <ol class="stages" aria-label="Stages">
        {base.stages.map((x, i) => (
          <li><button type="button" aria-current={x.id === stage ? 'step' : undefined} onClick={() => setStage(x.id)}><span class="stage-n">{i + 1}</span>{x.title}</button></li>
        ))}
      </ol>
      <section class="stage-panel" aria-live="polite">
        <p class="stage-title"><strong>{st.title}</strong></p>
        {panels[st.id]}
        <p class="small"><a href={`#/chapters/${st.chapter}`}>The chapter that explains this</a> · Model figures <Cite k={L3} /> · GPU figures <Cite k={H} /></p>
        <div class="stage-nav">
          <button type="button" disabled={idx === 0} onClick={() => setStage(base.stages[idx - 1].id)}>Previous stage</button>
          <button type="button" disabled={idx === base.stages.length - 1} onClick={() => setStage(base.stages[idx + 1].id)}>Next stage</button>
        </div>
      </section>
    </div>
  );
}
