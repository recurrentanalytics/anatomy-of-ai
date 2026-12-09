// Memory needed to train or serve a transformer. Formulas and their sources are in the registry text.
import type { ModelConfig } from './registry.ts';
import { modelStats } from './journey-core.ts';

export type TrainOpts = { seq: number; microBatch: number; optimiserBytesPerParam: number; weightBytes: number; gradBytes: number; recompute: boolean };

/** Training memory on one device before any sharding: ZeRO's accounting plus Korthikanti et al.'s activation estimate. */
export function trainingMemory(c: ModelConfig, o: TrainOpts) {
  const s = modelStats(c);
  const N = s.params;
  const weights = N * o.weightBytes;
  const grads = N * o.gradBytes;
  const optimiser = N * o.optimiserBytesPerParam;
  const perLayer = o.recompute
    ? 2 * o.seq * o.microBatch * s.d // only each layer's input is kept, in 16-bit
    : o.seq * o.microBatch * s.d * (34 + (5 * s.h * o.seq) / s.d);
  const activations = perLayer * s.L;
  return { N, weights, grads, optimiser, activations, total: weights + grads + optimiser + activations };
}

export function inferenceMemory(c: ModelConfig, weightBytes: number, context: number, batch: number, kvBytes = 2) {
  const s = modelStats(c);
  const weights = s.params * weightBytes;
  const kv = (s.kvBytesPerToken / 2) * kvBytes * context * batch;
  return { N: s.params, weights, kv, total: weights + kv };
}
