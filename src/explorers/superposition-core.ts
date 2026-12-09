// Superposition with random feature directions: how much do features interfere when many share few dimensions?
// For two independent random unit vectors in d dimensions, the squared cosine has mean exactly 1/d.
// Reading one feature by a dot product picks up interference from every other active feature,
// so with k other features active the noise has variance k/d (treating the cosines as independent).
import { Phi } from './evalnoise-core.ts';

export type SuperIn = { dims: number; features: number; active: number; threshold: number };

export function superposition(p: SuperIn) {
  const others = Math.max(0, p.active - 1) * (p.features > 1 ? 1 : 0);
  const sigma = Math.sqrt(Math.max(others, 1e-9) / p.dims);
  const meanAbsCos = Math.sqrt(2 / (Math.PI * p.dims)); // large-d limit of E|cos|
  const falseAlarm = 1 - Phi(p.threshold / sigma);      // an inactive feature reads above the threshold
  const miss = Phi((p.threshold - 1) / sigma);           // an active feature reads below it
  const falsePerInput = falseAlarm * Math.max(0, p.features - p.active);
  return { sigma, meanAbsCos, falseAlarm, miss, falsePerInput, ratio: p.features / p.dims };
}

/** Density of the cosine between two random unit vectors in d dimensions, unnormalised: (1 - c^2)^((d - 3) / 2). */
export function cosDensity(c: number, d: number) {
  return Math.exp(((d - 3) / 2) * Math.log(Math.max(1e-300, 1 - c * c)));
}

export function normalPdf(x: number, mu: number, s: number) {
  return Math.exp(-0.5 * ((x - mu) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));
}
