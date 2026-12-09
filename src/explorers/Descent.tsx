import { useEffect, useMemo, useRef, useState } from 'preact/hooks';
import type { ExplorerProps } from './mount.tsx';
import { Presets } from './ui.tsx';
import { SURFACES, descend, type Optimiser, type SurfaceId } from './descent-core.ts';

type P = { surface: SurfaceId; optimiser: Optimiser; lr: number; steps: number };
const W = 420, H = 300;

export default function Descent({ def, presetId }: ExplorerProps) {
  const [preset, setPreset] = useState(presetId);
  const [cfg, setCfg] = useState<P>(def.presets[presetId].params);
  const s = SURFACES[cfg.surface];
  const run = useMemo(() => descend(s, cfg.optimiser, cfg.lr, cfg.steps), [cfg]);
  const ref = useRef<HTMLCanvasElement>(null);
  const [x0, x1, y0, y1] = s.range;
  const px = (x: number) => ((x - x0) / (x1 - x0)) * W;
  const py = (y: number) => H - ((y - y0) / (y1 - y0)) * H;

  useEffect(() => {
    const ctx = ref.current!.getContext('2d')!;
    const img = ctx.createImageData(W, H);
    let lo = Infinity, hi = -Infinity;
    const vals = new Float64Array(W * H);
    for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
      const v = s.f(x0 + (i / W) * (x1 - x0), y1 - (j / H) * (y1 - y0));
      vals[j * W + i] = v; lo = Math.min(lo, v); hi = Math.max(hi, v);
    }
    for (let k = 0; k < vals.length; k++) {
      const t = Math.log1p(vals[k] - lo) / Math.log1p(hi - lo);
      const band = Math.abs(((t * 14) % 1) - 0.5) < 0.04 ? 30 : 0; // contour lines
      img.data[k * 4] = 20 + 40 * t + band; img.data[k * 4 + 1] = 26 + 30 * t + band; img.data[k * 4 + 2] = 38 + 50 * (1 - t) + band; img.data[k * 4 + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    ctx.strokeStyle = '#d8b26e'; ctx.lineWidth = 2; ctx.beginPath();
    run.path.forEach(([x, y], i) => (i ? ctx.lineTo(px(x), py(y)) : ctx.moveTo(px(x), py(y))));
    ctx.stroke();
    for (const [x, y] of run.path) { ctx.fillStyle = '#f3e2bd'; ctx.fillRect(px(x) - 1.5, py(y) - 1.5, 3, 3); }
    ctx.fillStyle = '#86c79a'; ctx.beginPath(); ctx.arc(px(run.path[0][0]), py(run.path[0][1]), 5, 0, 7); ctx.fill();
  }, [run]);

  const pick = (id: string) => { setPreset(id); setCfg(def.presets[id].params); };
  const set = (patch: Partial<P>) => setCfg({ ...cfg, ...patch });
  const last = run.losses[run.losses.length - 1];
  return (
    <div class="descent">
      <Presets def={def} active={preset} onPick={pick} />
      <div class="controls">
        <label>Surface
          <select value={cfg.surface} onChange={(e) => set({ surface: (e.target as HTMLSelectElement).value as SurfaceId })}>
            <option value="bowl">Round bowl</option><option value="valley">Narrow valley</option><option value="banana">Curved valley</option><option value="saddle">Saddle</option>
          </select>
        </label>
        <label>Optimiser
          <select value={cfg.optimiser} onChange={(e) => set({ optimiser: (e.target as HTMLSelectElement).value as Optimiser })}>
            <option value="sgd">Plain gradient descent</option><option value="momentum">Momentum</option><option value="adam">Adam</option>
          </select>
        </label>
        <label>Learning rate
          <input type="range" min={-3} max={0.3} step={0.05} value={Math.log10(cfg.lr)} onInput={(e) => set({ lr: +(10 ** +(e.target as HTMLInputElement).value).toPrecision(2) })} aria-valuetext={String(cfg.lr)} />
          <span class="mono">{cfg.lr}</span>
        </label>
        <label>Steps <input type="number" min={1} max={2000} value={cfg.steps} onInput={(e) => set({ steps: Math.max(1, Math.min(2000, +(e.target as HTMLInputElement).value || 1)) })} /></label>
      </div>
      <canvas ref={ref} width={W} height={H} class="descent-canvas" role="img" aria-label={`Loss surface with the optimiser's path. ${run.diverged ? 'The path diverged.' : `Final loss ${last.toPrecision(3)}.`}`} />
      <p aria-live="polite" class="small">{run.diverged ? <strong>Diverged: the steps grew until the numbers blew up.</strong> : <>After {run.path.length - 1} steps the loss is <strong>{last.toPrecision(3)}</strong>, starting from {run.losses[0].toPrecision(3)}. The green dot is the start.</>}</p>
    </div>
  );
}
