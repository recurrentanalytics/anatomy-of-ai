// Gradient descent on two-parameter loss surfaces, with three optimisers.

export type SurfaceId = 'bowl' | 'valley' | 'banana' | 'saddle';
export type Surface = { f: (x: number, y: number) => number; g: (x: number, y: number) => [number, number]; range: [number, number, number, number]; start: [number, number] };

export const SURFACES: Record<SurfaceId, Surface> = {
  // a round bowl: every direction is equally steep
  bowl: { f: (x, y) => x * x + y * y, g: (x, y) => [2 * x, 2 * y], range: [-2, 2, -2, 2], start: [-1.6, 1.4] },
  // a long narrow valley: steep across, shallow along
  valley: { f: (x, y) => 0.1 * x * x + 2 * y * y, g: (x, y) => [0.2 * x, 4 * y], range: [-4, 4, -2, 2], start: [-3.6, 1.2] },
  // Rosenbrock's curved valley, scaled
  banana: { f: (x, y) => (1 - x) ** 2 + 5 * (y - x * x) ** 2, g: (x, y) => [-2 * (1 - x) - 20 * x * (y - x * x), 10 * (y - x * x)], range: [-2, 2, -1, 3], start: [-1.5, 2.5] },
  // a saddle: downhill in one direction, uphill in the other
  saddle: { f: (x, y) => 0.5 * x * x - 0.5 * y * y + 0.05 * y ** 4, g: (x, y) => [x, -y + 0.2 * y ** 3], range: [-2, 2, -3, 3], start: [-1.8, 0.001] },
};

export type Optimiser = 'sgd' | 'momentum' | 'adam';

export function descend(s: Surface, opt: Optimiser, lr: number, steps: number, start = s.start): { path: [number, number][]; losses: number[]; diverged: boolean } {
  let [x, y] = start;
  let vx = 0, vy = 0, mx = 0, my = 0, sx = 0, sy = 0;
  const path: [number, number][] = [[x, y]];
  const losses = [s.f(x, y)];
  let diverged = false;
  for (let t = 1; t <= steps; t++) {
    const [gx, gy] = s.g(x, y);
    if (opt === 'sgd') { x -= lr * gx; y -= lr * gy; }
    else if (opt === 'momentum') { vx = 0.9 * vx + gx; vy = 0.9 * vy + gy; x -= lr * vx; y -= lr * vy; }
    else {
      mx = 0.9 * mx + 0.1 * gx; my = 0.9 * my + 0.1 * gy;
      sx = 0.999 * sx + 0.001 * gx * gx; sy = 0.999 * sy + 0.001 * gy * gy;
      const c1 = 1 - 0.9 ** t, c2 = 1 - 0.999 ** t;
      x -= (lr * mx / c1) / (Math.sqrt(sx / c2) + 1e-8);
      y -= (lr * my / c1) / (Math.sqrt(sy / c2) + 1e-8);
    }
    const l = s.f(x, y);
    if (!isFinite(l) || Math.abs(x) > 1e3 || Math.abs(y) > 1e3) { diverged = true; break; }
    path.push([x, y]);
    losses.push(l);
  }
  return { path, losses, diverged };
}

/** The tiny graph L = (w x + b - y)^2, evaluated forward and differentiated backward. */
export function backpropGraph(x: number, w: number, b: number, y: number) {
  const m = w * x, z = m + b, d = z - y, L = d * d;
  const dL_dd = 2 * d, dL_dz = dL_dd, dL_db = dL_dz, dL_dm = dL_dz, dL_dw = dL_dm * x, dL_dx = dL_dm * w;
  return { m, z, d, L, dL_dd, dL_dz, dL_db, dL_dm, dL_dw, dL_dx };
}
