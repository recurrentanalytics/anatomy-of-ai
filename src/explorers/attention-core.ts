// Scaled dot-product attention for one query, as in Vaswani et al. (2017) section 3.2.1,
// and the arithmetic of choosing a next token: temperature and nucleus (top-p) sampling,
// as in Holtzman et al. (2020).

export type Vec = number[];
export const dot = (a: Vec, b: Vec) => a.reduce((s, x, i) => s + x * b[i], 0);

export function softmax(xs: number[]): number[] {
  const finite = xs.filter((x) => x !== -Infinity);
  if (!finite.length) return xs.map(() => 0);
  const m = Math.max(...finite);
  const e = xs.map((x) => (x === -Infinity ? 0 : Math.exp(x - m)));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

/** Scores q·k/√d for every key, with keys after position `at` masked out when causal. */
export function attend(q: Vec, keys: Vec[], at: number, causal: boolean) {
  const d = q.length;
  const scores = keys.map((k, j) => (causal && j > at ? -Infinity : dot(q, k) / Math.sqrt(d)));
  return { scores, weights: softmax(scores) };
}

/** Weighted average of value vectors. */
export const mix = (weights: number[], values: Vec[]): Vec =>
  values[0].map((_, i) => values.reduce((s, v, j) => s + weights[j] * v[i], 0));

/** Probabilities after dividing logits by a temperature. */
export const withTemperature = (logits: number[], T: number) => softmax(logits.map((l) => l / T));

/** The smallest set of most likely tokens whose probabilities sum to at least p, renormalised. */
export function nucleus(probs: number[], p: number): { kept: boolean[]; probs: number[] } {
  const order = probs.map((x, i) => [x, i] as const).sort((a, b) => b[0] - a[0]);
  const kept = probs.map(() => false);
  let sum = 0;
  for (const [x, i] of order) { kept[i] = true; sum += x; if (sum >= p - 1e-12) break; }
  const z = probs.reduce((s, x, i) => s + (kept[i] ? x : 0), 0);
  return { kept, probs: probs.map((x, i) => (kept[i] ? x / z : 0)) };
}

/** Deterministic pseudo-random draws so a preset always shows the same sample. */
export function drawMany(probs: number[], n: number, seed = 1): number[] {
  let s = seed >>> 0;
  const rand = () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const counts = probs.map(() => 0);
  for (let k = 0; k < n; k++) {
    let r = rand(), i = 0;
    while (i < probs.length - 1 && r >= probs[i]) { r -= probs[i]; i++; }
    while (probs[i] === 0 && i > 0) i--; // guard against rounding landing on a dropped token
    counts[i]++;
  }
  return counts;
}
