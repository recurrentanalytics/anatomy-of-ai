// The optimum of the KL-regularised reward objective used in RLHF has a closed form
// (Rafailov et al. 2023, eq. 4): pi(y) = pi_ref(y) exp(r(y) / beta) / Z.
// Here the "responses" are a handful of whole answers, so the sums are exact.

export type Resp = { label: string; ref: number; reward: number; quality: number };

export function policy(rs: Resp[], beta: number): number[] {
  const logits = rs.map((r) => Math.log(r.ref) + r.reward / beta);
  const m = Math.max(...logits);
  const e = logits.map((l) => Math.exp(l - m));
  const z = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / z);
}

/** KL(pi || pi_ref) in nats. */
export const kl = (rs: Resp[], p: number[]) => p.reduce((s, x, i) => s + (x > 0 ? x * Math.log(x / rs[i].ref) : 0), 0);
export const expect = (p: number[], xs: number[]) => p.reduce((s, x, i) => s + x * xs[i], 0);

export function summary(rs: Resp[], beta: number) {
  const p = policy(rs, beta);
  return { p, kl: kl(rs, p), reward: expect(p, rs.map((r) => r.reward)), quality: expect(p, rs.map((r) => r.quality)) };
}
