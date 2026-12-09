// Exact encoding of a number into small floating-point and integer formats.
// Pure functions, tested by scripts/test-explorers.ts.

export type FloatFormat = { id: string; label: string; kind: 'float'; e: number; m: number; bias: number; ieee: boolean };
export type IntFormat = { id: string; label: string; kind: 'int'; bits: number };
export type Format = FloatFormat | IntFormat;

export const FORMATS: Format[] = [
  { id: 'fp32', label: 'FP32', kind: 'float', e: 8, m: 23, bias: 127, ieee: true },
  { id: 'fp16', label: 'FP16', kind: 'float', e: 5, m: 10, bias: 15, ieee: true },
  { id: 'bf16', label: 'BF16', kind: 'float', e: 8, m: 7, bias: 127, ieee: true },
  { id: 'e5m2', label: 'FP8 E5M2', kind: 'float', e: 5, m: 2, bias: 15, ieee: true },
  { id: 'e4m3', label: 'FP8 E4M3', kind: 'float', e: 4, m: 3, bias: 7, ieee: false },
  { id: 'int8', label: 'INT8', kind: 'int', bits: 8 },
  { id: 'int4', label: 'INT4', kind: 'int', bits: 4 },
];

export type Encoded = {
  bits: string; // full bit string, most significant first
  parts: { sign?: string; exponent?: string; mantissa?: string; int?: string };
  value: number; // the value the bits represent
  status: 'exact' | 'rounded' | 'overflow' | 'underflow' | 'subnormal' | 'clamped';
  note?: string;
};

function roundHalfEven(v: number): number {
  const f = Math.floor(v);
  const d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

const bin = (n: number, width: number) => n.toString(2).padStart(width, '0');

export function maxFinite(f: FloatFormat): number {
  const maxExpField = f.ieee ? 2 ** f.e - 2 : 2 ** f.e - 1;
  const maxMan = f.ieee ? 2 ** f.m - 1 : 2 ** f.m - 2; // E4M3 keeps all-ones mantissa at the top exponent for NaN
  return 2 ** (maxExpField - f.bias) * (1 + maxMan / 2 ** f.m);
}

export function encodeFloat(x: number, f: FloatFormat): Encoded {
  const sign = x < 0 || Object.is(x, -0) ? 1 : 0;
  const a = Math.abs(x);
  const emin = 1 - f.bias;
  const maxExpField = f.ieee ? 2 ** f.e - 2 : 2 ** f.e - 1;
  const maxMan = f.ieee ? 2 ** f.m - 1 : 2 ** f.m - 2;
  const pack = (expField: number, man: number, value: number, status: Encoded['status'], note?: string): Encoded => {
    const s = String(sign);
    const ex = bin(expField, f.e);
    const mn = bin(man, f.m);
    return { bits: s + ex + mn, parts: { sign: s, exponent: ex, mantissa: mn }, value: sign ? -value : value, status, note };
  };
  if (!isFinite(a)) return f.ieee ? pack(2 ** f.e - 1, 0, Infinity, 'overflow') : pack(maxExpField, maxMan, maxFinite(f), 'clamped', 'no infinity in this format');
  if (a === 0) return pack(0, 0, 0, 'exact');

  let E = Math.floor(Math.log2(a));
  if (2 ** E > a) E -= 1; // guard against log2 rounding
  if (2 ** (E + 1) <= a) E += 1;

  if (E < emin) {
    // subnormal range: value = q * 2^(emin - m)
    const q = roundHalfEven(a / 2 ** (emin - f.m));
    if (q === 0) return pack(0, 0, 0, 'underflow', 'too small: rounds to zero');
    if (q >= 2 ** f.m) return pack(1, 0, 2 ** emin, 'rounded');
    const v = q * 2 ** (emin - f.m);
    return pack(0, q, v, v === a ? 'subnormal' : 'subnormal', 'subnormal: below the smallest normal number, precision is lost');
  }
  let q = roundHalfEven(a / 2 ** (E - f.m));
  if (q === 2 ** (f.m + 1)) {
    E += 1;
    q = 2 ** f.m;
  }
  const expField = E + f.bias;
  const man = q - 2 ** f.m;
  if (expField > maxExpField || (expField === maxExpField && man > maxMan)) {
    return f.ieee
      ? pack(2 ** f.e - 1, 0, Infinity, 'overflow', 'too large: becomes infinity')
      : pack(maxExpField, maxMan, maxFinite(f), 'clamped', 'too large: this explorer clamps to the largest value');
  }
  const v = q * 2 ** (E - f.m);
  return pack(expField, man, v, v === a ? 'exact' : 'rounded');
}

/** Symmetric integer quantisation with one scale: scale = range / qmax. */
export function encodeInt(x: number, bits: number, range: number): Encoded & { scale: number; q: number } {
  const qmax = 2 ** (bits - 1) - 1;
  const qmin = -(2 ** (bits - 1));
  const scale = range / qmax;
  const raw = roundHalfEven(x / scale);
  const q = Math.max(qmin, Math.min(qmax, raw));
  const twos = q < 0 ? 2 ** bits + q : q;
  const b = bin(twos, bits);
  const value = q * scale;
  return { bits: b, parts: { int: b }, value, q, scale, status: raw !== q ? 'clamped' : value === x ? 'exact' : 'rounded', note: raw !== q ? 'outside the range: clamped' : undefined };
}

export function encode(x: number, f: Format, intRange: number) {
  return f.kind === 'float' ? encodeFloat(x, f) : encodeInt(x, f.bits, intRange);
}
