// The roofline model: an operation's time is bounded below by its arithmetic at peak speed and by its
// memory traffic at full bandwidth, whichever is larger. Arithmetic intensity = FLOPs per byte moved.

export type Op = { flops: number; bytes: number };

/** C = A B with A of M x K and B of K x N: 2MNK FLOPs; read A and B, write C once each. */
export const matmul = (M: number, N: number, K: number, b: number): Op => ({ flops: 2 * M * N * K, bytes: (M * K + K * N + M * N) * b });

/** y = x + z over n elements: one FLOP each; read two inputs, write one output. */
export const elementwise = (n: number, b: number): Op => ({ flops: n, bytes: 3 * n * b });

export function roofline(op: Op, peak: number, bw: number) {
  const I = op.flops / op.bytes;
  const ridge = peak / bw;
  const tCompute = op.flops / peak, tMemory = op.bytes / bw;
  const t = Math.max(tCompute, tMemory);
  return { I, ridge, tCompute, tMemory, t, bound: tMemory > tCompute ? 'memory' as const : 'compute' as const, attainable: Math.min(peak, bw * I), fraction: Math.min(1, (bw * I) / peak) };
}
