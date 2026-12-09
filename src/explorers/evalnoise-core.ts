// Sampling noise in benchmark scores, following Miller (2024): the standard error of a mean
// accuracy over n independent questions is sqrt(p(1 - p) / n) (eq. 2), and comparisons between
// two models on the same questions should use paired differences.

export const se = (p: number, n: number) => Math.sqrt((p * (1 - p)) / n);

/** Standard normal cumulative distribution (Abramowitz and Stegun 7.1.26 via erf). */
export function Phi(z: number): number {
  const t = 1 / (1 + 0.3275911 * Math.abs(z) / Math.SQRT2);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-(z * z) / 2);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

/**
 * Chance that the weaker model measures at least as high as the stronger one.
 * rho is the correlation between the two models' per-question results (0 for independent question sets).
 */
export function flipChance(pa: number, pb: number, n: number, rho = 0) {
  const sa = se(pa, n), sb = se(pb, n);
  const sd = Math.sqrt(Math.max(1e-12, sa * sa + sb * sb - 2 * rho * sa * sb));
  return { sd, p: Phi(-Math.abs(pb - pa) / sd) };
}

/** Unbiased pass@k from n samples with c correct (Chen et al. 2021, figure 3). */
export function passAtK(n: number, c: number, k: number): number {
  if (n - c < k) return 1;
  let prod = 1;
  for (let i = n - c + 1; i <= n; i++) prod *= 1 - k / i;
  return 1 - prod;
}
