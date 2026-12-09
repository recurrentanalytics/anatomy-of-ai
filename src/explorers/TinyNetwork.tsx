import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets } from './ui.tsx';
import { MLP, dataset, type Activation, type DatasetId } from './mlp-core.ts';

type P = { data: DatasetId; hidden: number[]; activation: Activation; lr: number; steps: number };
const SIZE = 280, GRID = 56;

export default function TinyNetwork({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const init = def.presets[preset].params as P;
  const [cfg, setCfg] = useState<P>(init);
  const [running, setRunning] = useState(false);
  const [stats, setStats] = useState({ step: 0, loss: NaN, acc: NaN });
  const data = useMemo(() => dataset(cfg.data, 220, 11), [cfg.data]);
  const net = useRef<MLP>(new MLP(cfg.hidden, cfg.activation));
  const canvas = useRef<HTMLCanvasElement>(null);
  const history = useRef<number[]>([]);

  const reset = (c = cfg) => {
    net.current = new MLP(c.hidden, c.activation);
    history.current = [];
    setStats({ step: 0, loss: NaN, acc: net.current.accuracy(data) });
  };
  useEffect(() => { reset(cfg); }, [cfg.data, cfg.hidden.join(','), cfg.activation]);

  const train = (n: number) => {
    let loss = NaN;
    for (let i = 0; i < n; i++) loss = net.current.step(data, cfg.lr);
    history.current.push(loss);
    setStats((s) => ({ step: s.step + n, loss, acc: net.current.accuracy(data) }));
  };

  useEffect(() => {
    if (!running) return;
    let id = 0;
    const tick = () => {
      train(5);
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [running, cfg, data]);

  // draw prediction map and points
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d');
    if (!ctx) return;
    const cell = SIZE / GRID;
    for (let i = 0; i < GRID; i++) for (let j = 0; j < GRID; j++) {
      const x = (i + 0.5) / GRID * 2 - 1, y = 1 - (j + 0.5) / GRID * 2;
      const p = net.current.predict(x, y);
      const a = Math.abs(p - 0.5) * 2;
      ctx.fillStyle = p > 0.5 ? `rgba(216,178,110,${0.08 + 0.5 * a})` : `rgba(143,184,222,${0.08 + 0.5 * a})`;
      ctx.fillRect(i * cell, j * cell, cell + 0.5, cell + 0.5);
    }
    for (const pt of data) {
      ctx.beginPath();
      ctx.arc((pt.x + 1) / 2 * SIZE, (1 - pt.y) / 2 * SIZE, 3.2, 0, Math.PI * 2);
      ctx.fillStyle = pt.label ? '#f0c879' : '#9fcaf0';
      ctx.strokeStyle = '#0f1115';
      ctx.lineWidth = 1;
      ctx.fill(); ctx.stroke();
    }
  }, [stats, data]);

  const pick = (id: string) => { setRunning(false); setPreset(id); setCfg(def.presets[id].params); };
  const set = (patch: Partial<P>) => { setRunning(false); setCfg({ ...cfg, ...patch }); };
  const hist = history.current;
  const maxL = Math.max(0.8, ...hist.filter(isFinite));
  const spark = hist.map((l, i) => `${(i / Math.max(1, hist.length - 1)) * 200},${50 - (l / maxL) * 48}`).join(' ');

  return (
    <div class="tinynet">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Data
          <select value={cfg.data} onChange={(e) => set({ data: (e.target as HTMLSelectElement).value as DatasetId })}>
            <option value="line">A straight boundary</option><option value="xor">Opposite corners (XOR)</option><option value="circle">A circle</option><option value="spiral">Two spirals</option>
          </select>
        </label>
        <label>Hidden layers
          <select value={cfg.hidden.length} onChange={(e) => { const k = +(e.target as HTMLSelectElement).value; set({ hidden: Array(k).fill(cfg.hidden[0] ?? 4) }); }}>
            <option value={1}>1</option><option value={2}>2</option><option value={3}>3</option>
          </select>
        </label>
        <label>Neurons per layer
          <input type="number" min={1} max={32} value={cfg.hidden[0]} onInput={(e) => { const n = Math.max(1, Math.min(32, +(e.target as HTMLInputElement).value || 1)); set({ hidden: cfg.hidden.map(() => n) }); }} />
        </label>
        <label>Activation
          <select value={cfg.activation} onChange={(e) => set({ activation: (e.target as HTMLSelectElement).value as Activation })}>
            <option value="relu">ReLU</option><option value="tanh">tanh</option><option value="linear">none (linear)</option>
          </select>
        </label>
        <label>Learning rate
          <select value={cfg.lr} onChange={(e) => set({ lr: +(e.target as HTMLSelectElement).value })}>
            {[0.003, 0.01, 0.03, 0.1, 0.3].map((v) => <option value={v}>{v}</option>)}
          </select>
        </label>
      </div>
      <div class="tinynet-main">
        <canvas ref={canvas} width={SIZE} height={SIZE} role="img" aria-label={`Map of the network's prediction over the plane with the training points. Accuracy ${(stats.acc * 100).toFixed(0)} percent.`} />
        <div class="tinynet-side">
          <div class="btns">
            <button type="button" class="preset" onClick={() => setRunning(!running)}>{running ? 'Pause' : 'Train'}</button>
            <button type="button" class="preset" onClick={() => train(1)}>One step</button>
            <button type="button" class="preset" onClick={() => { setRunning(false); reset(); }}>Reset</button>
          </div>
          <dl class="stats" aria-live="polite">
            <div class="stat"><dt>Training steps</dt><dd>{stats.step}</dd></div>
            <div class="stat"><dt>Loss (cross-entropy)</dt><dd>{isFinite(stats.loss) ? stats.loss.toFixed(3) : 'not trained'}</dd></div>
            <div class="stat"><dt>Accuracy on these points</dt><dd>{(stats.acc * 100).toFixed(0)}%</dd></div>
            <div class="stat"><dt>Parameters</dt><dd>{net.current.paramCount()}</dd></div>
          </dl>
          <svg viewBox="0 0 200 52" class="spark" role="img" aria-label="Loss over training"><polyline points={spark} /></svg>
          <p class="small muted">Gold and blue are the two classes. Shading is the network's guess, stronger where it is more confident.</p>
        </div>
      </div>
    </div>
  );
}
