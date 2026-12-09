// A tiny multilayer perceptron trained in the browser. Plain arrays, no libraries, deterministic.

export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const gauss = (r: () => number) => Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());

export type Point = { x: number; y: number; label: 0 | 1 };
export type DatasetId = 'line' | 'xor' | 'circle' | 'spiral';

/** Synthetic two-class data in the square from -1 to 1. */
export function dataset(id: DatasetId, n = 200, seed = 1, noise = 0.05): Point[] {
  const r = rng(seed);
  const pts: Point[] = [];
  for (let i = 0; i < n; i++) {
    let x = r() * 2 - 1, y = r() * 2 - 1, label: 0 | 1 = 0;
    if (id === 'line') label = y > 0.6 * x - 0.1 ? 1 : 0;
    else if (id === 'xor') label = x * y > 0 ? 1 : 0;
    else if (id === 'circle') label = x * x + y * y < 0.45 ? 1 : 0;
    else {
      const cls = i % 2;
      const t = (i / n) * 3.2 + 0.25;
      const ang = t * 2.4 + cls * Math.PI;
      const rad = t / 3.6;
      x = rad * Math.cos(ang);
      y = rad * Math.sin(ang);
      label = cls as 0 | 1;
    }
    pts.push({ x: x + noise * gauss(r), y: y + noise * gauss(r), label });
  }
  return pts;
}

export type Activation = 'relu' | 'tanh' | 'linear';
const act = (a: Activation, z: number) => (a === 'relu' ? (z > 0 ? z : 0) : a === 'tanh' ? Math.tanh(z) : z);
const dact = (a: Activation, z: number, out: number) => (a === 'relu' ? (z > 0 ? 1 : 0) : a === 'tanh' ? 1 - out * out : 1);
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

export class MLP {
  sizes: number[];
  W: number[][][]; // W[l][j][i]: from unit i of layer l to unit j of layer l+1
  b: number[][];
  act: Activation;
  // Adam state
  mW: number[][][]; vW: number[][][]; mb: number[][]; vb: number[][]; t = 0;

  constructor(hidden: number[], activation: Activation, seed = 7) {
    this.sizes = [2, ...hidden, 1];
    this.act = activation;
    const r = rng(seed);
    this.W = []; this.b = [];
    for (let l = 0; l < this.sizes.length - 1; l++) {
      const nin = this.sizes[l], nout = this.sizes[l + 1];
      const scale = Math.sqrt(2 / nin); // He-style initialisation
      this.W.push(Array.from({ length: nout }, () => Array.from({ length: nin }, () => gauss(r) * scale)));
      this.b.push(Array.from({ length: nout }, () => 0));
    }
    const zeroW = () => this.W.map((m) => m.map((row) => row.map(() => 0)));
    const zeroB = () => this.b.map((v) => v.map(() => 0));
    this.mW = zeroW(); this.vW = zeroW(); this.mb = zeroB(); this.vb = zeroB();
  }

  /** Returns pre-activations and activations of every layer; the output is a probability. */
  forward(x: number, y: number) {
    const zs: number[][] = [];
    const as: number[][] = [[x, y]];
    for (let l = 0; l < this.W.length; l++) {
      const last = l === this.W.length - 1;
      const z = this.W[l].map((row, j) => row.reduce((s, w, i) => s + w * as[l][i], this.b[l][j]));
      zs.push(z);
      as.push(last ? z.map(sigmoid) : z.map((v) => act(this.act, v)));
    }
    return { zs, as, p: as[as.length - 1][0] };
  }

  predict(x: number, y: number) {
    return this.forward(x, y).p;
  }

  /** One full-batch step on binary cross-entropy. Returns the loss before the step. */
  step(data: Point[], lr: number, optimiser: 'sgd' | 'adam' = 'adam') {
    const gW = this.W.map((m) => m.map((row) => row.map(() => 0)));
    const gb = this.b.map((v) => v.map(() => 0));
    let loss = 0;
    for (const pt of data) {
      const { zs, as, p } = this.forward(pt.x, pt.y);
      const pc = Math.min(1 - 1e-7, Math.max(1e-7, p));
      loss += -(pt.label * Math.log(pc) + (1 - pt.label) * Math.log(1 - pc));
      let delta = [p - pt.label]; // gradient of the loss at the output pre-activation
      for (let l = this.W.length - 1; l >= 0; l--) {
        for (let j = 0; j < delta.length; j++) {
          gb[l][j] += delta[j];
          for (let i = 0; i < as[l].length; i++) gW[l][j][i] += delta[j] * as[l][i];
        }
        if (l > 0) {
          const prev = as[l].map((_, i) => delta.reduce((s, d, j) => s + d * this.W[l][j][i], 0));
          delta = prev.map((g, i) => g * dact(this.act, zs[l - 1][i], as[l][i]));
        }
      }
    }
    const n = data.length;
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const upd = (w: number, g: number, m: number[], v: number[], k: number) => {
      g /= n;
      if (optimiser === 'sgd') return w - lr * g;
      m[k] = b1 * m[k] + (1 - b1) * g;
      v[k] = b2 * v[k] + (1 - b2) * g * g;
      const mh = m[k] / (1 - b1 ** this.t), vh = v[k] / (1 - b2 ** this.t);
      return w - (lr * mh) / (Math.sqrt(vh) + eps);
    };
    for (let l = 0; l < this.W.length; l++) {
      for (let j = 0; j < this.W[l].length; j++) {
        for (let i = 0; i < this.W[l][j].length; i++) this.W[l][j][i] = upd(this.W[l][j][i], gW[l][j][i], this.mW[l][j], this.vW[l][j], i);
        this.b[l][j] = upd(this.b[l][j], gb[l][j], this.mb[l], this.vb[l], j);
      }
    }
    return loss / n;
  }

  accuracy(data: Point[]) {
    return data.filter((p) => (this.predict(p.x, p.y) > 0.5 ? 1 : 0) === p.label).length / data.length;
  }

  paramCount() {
    return this.W.reduce((s, m) => s + m.length * m[0].length, 0) + this.b.reduce((s, v) => s + v.length, 0);
  }
}
