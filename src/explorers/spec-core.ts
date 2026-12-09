// Speculative decoding (Leviathan et al. 2023): a draft model proposes gamma tokens, the target checks them in one run.
/** Expected tokens produced per run of the target model, equation (1). */
export function expectedTokens(alpha: number, gamma: number) {
  if (alpha >= 1) return gamma + 1;
  return (1 - alpha ** (gamma + 1)) / (1 - alpha);
}
/** Expected walltime improvement, Theorem 3.8; c is the draft's run time relative to the target's. */
export function speedup(alpha: number, gamma: number, c: number) {
  return expectedTokens(alpha, gamma) / (gamma * c + 1);
}
/** Expected factor of increase in arithmetic, Theorem 3.11, with chat the draft's relative arithmetic per token. */
export function opsFactor(alpha: number, gamma: number, chat: number) {
  return (gamma * chat + gamma + 1) / expectedTokens(alpha, gamma);
}
export function bestGamma(alpha: number, c: number, max = 16) {
  let best = 1;
  for (let g = 1; g <= max; g++) if (speedup(alpha, g, c) > speedup(alpha, best, c)) best = g;
  return best;
}
