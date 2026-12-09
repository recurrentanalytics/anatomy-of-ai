// Checks the explorer maths against values published in the sources and against the platform's own FP32.
import { FORMATS, encodeFloat, encodeInt, maxFinite, type FloatFormat } from '../src/explorers/numformat-core.ts';
import { modelStats } from '../src/explorers/journey-core.ts';
import { explorers } from '../src/explorers/registry.ts';

let fails = 0;
const eq = (name: string, got: number | string, want: number | string, tol = 0) => {
  const ok = got === want || (typeof want === 'number' && Math.abs((got as number) - want) <= tol * Math.abs(want));
  if (!ok) { console.log(`FAIL ${name}: got ${got}, want ${want}`); fails++; }
};
const F = Object.fromEntries(FORMATS.map((f) => [f.id, f])) as Record<string, FloatFormat>;

// Published maxima: Kalamkar et al. Table 1, Micikevicius et al. 2022 Table 1
eq('fp16 max', maxFinite(F.fp16), 65504);
eq('fp32 max', maxFinite(F.fp32), 3.4028234663852886e38, 1e-12);
eq('bf16 max', maxFinite(F.bf16), 3.3895313892515355e38, 1e-12);
eq('e4m3 max', maxFinite(F.e4m3), 448);
eq('e5m2 max', maxFinite(F.e5m2), 57344);
// FP32 agrees with the platform for many values
for (const x of [Math.PI, 0.1, 1e-40, 1e-8, 65504.5, 3e38, 123456789, -2.5, 1 / 3]) eq(`fp32 ${x}`, encodeFloat(x, F.fp32).value, Math.fround(x));
// FP16 smallest subnormal 2^-24 (about 5.96e-8), and underflow below half of it
eq('fp16 min subnormal', encodeFloat(2 ** -24, F.fp16).value, 2 ** -24);
eq('fp16 1e-8 underflows', encodeFloat(1e-8, F.fp16).value, 0);
eq('bf16 keeps 1e-8', encodeFloat(1e-8, F.bf16).status, 'rounded');
eq('fp16 overflow', encodeFloat(70000, F.fp16).value, Infinity);
eq('e4m3 clamps', encodeFloat(70000, F.e4m3).value, 448);
eq('bf16 pi bits', encodeFloat(Math.PI, F.bf16).bits, '0100000001001001');
eq('fp16 one', encodeFloat(1, F.fp16).bits, '0011110000000000');
eq('int4 0.37 range 1', encodeInt(0.37, 4, 1).q, 3);
eq('int4 -1 range 1', encodeInt(-1, 4, 1).bits, '1001');

// Llama 3 8B parameter count from its published configuration should land near "8B"
const s = modelStats(explorers['token-journey'].presets.default.params.models['llama3-8b']);
eq('llama3 8b params', Math.round(s.params / 1e6), 8030, 0.001);
eq('llama3 8b kv bytes per token', s.kvBytesPerToken, 131072);
const s70 = modelStats(explorers['token-journey'].presets.default.params.models['llama3-70b']);
eq('llama3 70b params near 70.6B', Math.round(s70.params / 1e8) / 10, 70.6, 0.01);

if (fails) process.exit(1);
console.log('explorer maths: all checks pass');
