// Sizes and times for one token through a decoder-only transformer with grouped-query attention
// and a SwiGLU feed-forward block (the Llama 3 design). Pure functions; see scripts/test-explorers.ts.
import type { ModelConfig } from './registry.ts';

export const BYTES_BF16 = 2;

export function modelStats(c: ModelConfig) {
  const L = c.layers.value, d = c.dModel.value, ffn = c.ffn.value, h = c.heads.value, kv = c.kvHeads.value, V = c.vocab.value;
  const headDim = d / h;
  const attnQO = 2 * d * d; // query and output projections
  const attnKV = 2 * d * (kv * headDim); // key and value projections, shared across query heads
  const mlp = 3 * d * ffn; // SwiGLU: three matrices
  const perLayer = attnQO + attnKV + mlp;
  const embed = V * d; // input embedding table
  const unembed = V * d; // output projection, assumed separate (untied)
  const params = L * perLayer + embed + unembed;
  const kvBytesPerToken = 2 * L * kv * headDim * BYTES_BF16; // keys and values, every layer
  return { L, d, ffn, h, kv, V, headDim, attnQO, attnKV, mlp, perLayer, embed, unembed, params, kvBytesPerToken };
}

/** Forward FLOPs for one new token: two per weight used, plus attention over the context (Kaplan et al. eq. 2.2). */
export function flopsPerToken(c: ModelConfig, context: number) {
  const s = modelStats(c);
  const matmul = 2 * (s.params - s.embed); // the embedding lookup is a copy, not a multiplication
  const attention = 2 * s.L * context * s.d; // scores and weighted sum, roughly
  return { matmul, attention, total: matmul + attention };
}

/** Lower bound on the time for one decoding step if every byte of weights and KV cache must be read once. */
export function decodeStep(c: ModelConfig, context: number, batch: number, bandwidthBytesPerS: number) {
  const s = modelStats(c);
  const weightBytes = s.params * BYTES_BF16;
  const kvBytes = s.kvBytesPerToken * context * batch;
  const seconds = (weightBytes + kvBytes) / bandwidthBytesPerS;
  return { weightBytes, kvBytes, seconds, tokensPerSecondPerUser: 1 / seconds, tokensPerSecondTotal: batch / seconds };
}
