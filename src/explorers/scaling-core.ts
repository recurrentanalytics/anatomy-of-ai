// The Chinchilla parametric loss fit, Hoffmann et al. (2022) eq. 10:
//   L(N, D) = E + A / N^alpha + B / D^beta, with E = 1.69, A = 406.4, B = 410.7, alpha = 0.34, beta = 0.28.
// Training compute is approximated as C = 6 N D (Kaplan et al. 2020).

export type Fit = { E: number; A: number; B: number; alpha: number; beta: number };

export const loss = (f: Fit, N: number, D: number) => f.E + f.A / N ** f.alpha + f.B / D ** f.beta;
export const tokensFor = (C: number, N: number) => C / (6 * N);

/** Minimise L subject to 6ND = C. Closed form from setting dL/dN = 0. */
export function optimum(f: Fit, C: number) {
  const G = ((f.alpha * f.A) / (f.beta * f.B)) ** (1 / (f.alpha + f.beta));
  const N = G * (C / 6) ** (f.beta / (f.alpha + f.beta));
  const D = tokensFor(C, N);
  return { N, D, L: loss(f, N, D) };
}

/** Loss along the IsoFLOP curve for a fixed budget, at log-spaced model sizes. */
export function isoflop(f: Fit, C: number, lo = 1e7, hi = 1e13, n = 120) {
  const pts: { N: number; L: number }[] = [];
  for (let i = 0; i <= n; i++) {
    const N = lo * (hi / lo) ** (i / n);
    pts.push({ N, L: loss(f, N, tokensFor(C, N)) });
  }
  return pts;
}
