// Serving a model: memory for weights and KV cache, and a roofline lower bound on each decoding step.
import type { ModelConfig } from './registry.ts';
import { modelStats, flopsPerToken } from './journey-core.ts';

export type ServeIn = {
  gpus: number; memGB: number; bwTBs: number; peakTflops: number;
  weightBytes: number; kvBytes: number; context: number; batch: number;
};

export function serve(c: ModelConfig, p: ServeIn) {
  const s = modelStats(c);
  const weights = s.params * p.weightBytes;
  const kvPerSeq = (s.kvBytesPerToken / 2) * p.kvBytes * p.context;
  const kv = kvPerSeq * p.batch;
  const capacity = p.gpus * p.memGB * 1e9;
  const fitsWeights = weights <= capacity;
  const fits = weights + kv <= capacity;
  const maxBatch = fitsWeights ? Math.floor((capacity - weights) / kvPerSeq) : 0;
  const memS = (weights + kv) / (p.gpus * p.bwTBs * 1e12);
  const compS = (p.batch * flopsPerToken(c, p.context).total) / (p.gpus * p.peakTflops * 1e12);
  const stepS = Math.max(memS, compS);
  return {
    params: s.params, weights, kvPerSeq, kv, capacity, fits, fitsWeights, maxBatch,
    memS, compS, stepS, bound: memS >= compS ? 'memory' : 'compute',
    perUser: 1 / stepS, total: p.batch / stepS,
  };
}
