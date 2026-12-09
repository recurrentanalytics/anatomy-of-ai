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

// ---- phase 3 explorers
{
  const { MLP, dataset } = await import('../src/explorers/mlp-core.ts');
  const { SURFACES, descend, backpropGraph } = await import('../src/explorers/descent-core.ts');
  const { trainingMemory } = await import('../src/explorers/memory-core.ts');
  const xor = dataset('xor', 200, 3);
  const lin = new MLP([8], 'linear', 5); for (let i = 0; i < 400; i++) lin.step(xor, 0.03);
  const relu = new MLP([8], 'relu', 5); for (let i = 0; i < 400; i++) relu.step(xor, 0.03);
  if (lin.accuracy(xor) > 0.75) { console.log(`FAIL linear net should not solve XOR, got ${lin.accuracy(xor)}`); process.exitCode = 1; }
  if (relu.accuracy(xor) < 0.93) { console.log(`FAIL relu net should solve XOR, got ${relu.accuracy(xor)}`); process.exitCode = 1; }
  const ok = descend(SURFACES.bowl, 'sgd', 0.1, 100);
  const bad = descend(SURFACES.bowl, 'sgd', 1.1, 100);
  if (ok.losses.at(-1)! > 1e-6 || !bad.diverged) { console.log('FAIL descent on the bowl'); process.exitCode = 1; }
  const g = backpropGraph(2, 0.5, 1, 3);
  eq('backprop L', g.L, 1); eq('backprop dw', g.dL_dw, -4); eq('backprop db', g.dL_db, -2); eq('backprop dx', g.dL_dx, -1);
  // ZeRO: 16 bytes per parameter for mixed-precision Adam, before activations
  const m = trainingMemory(explorers['token-journey'].presets.default.params.models['llama3-8b'], { seq: 1, microBatch: 0, optimiserBytesPerParam: 12, weightBytes: 2, gradBytes: 2, recompute: false });
  eq('zero 16 bytes/param', (m.weights + m.grads + m.optimiser) / m.N, 16);
  if (process.exitCode) process.exit(1);
  console.log(`phase 3 maths: xor linear ${lin.accuracy(xor)}, relu ${relu.accuracy(xor)}; descent ok`);
}

// ---------------------------------------------------------------- tokenizer (BPE)
{
  const { train, encode, CORPUS, SAMPLES } = await import('../src/explorers/bpe-core.ts');
  const check = (name: string, ok: boolean) => { if (!ok) { console.log(`FAIL ${name}`); process.exitCode = 1; } };
  const { merges } = train(CORPUS, 1000);
  check('bpe learns some merges', merges.length > 100);
  check('bpe merge counts never increase', merges.every((m, i) => i === 0 || m.count <= merges[i - 1].count));
  let prev = Infinity, ok = true;
  for (const n of [0, 10, 50, 100, merges.length]) {
    const t = encode(CORPUS, merges.slice(0, n));
    if (t.join('') !== CORPUS) ok = false;
    if (t.length >= prev && n > 0) ok = false;
    prev = t.length;
  }
  check('bpe is lossless and each batch of merges shortens the training text', ok);
  check('bpe with no merges gives one token per character', encode('river', []).length === 5);
  for (const s of Object.values(SAMPLES)) check(`bpe round-trips "${s.label}"`, encode(s.text, merges).join('') === s.text);
  const en = SAMPLES.english.text, de = SAMPLES.german.text;
  check('bpe trained on English spends more tokens per character on German', encode(de, merges).length / de.length > encode(en, merges).length / en.length);
}

if (fails || process.exitCode) process.exit(1);
console.log('tokenizer maths: ok');

// ---------------------------------------------------------------- attention and sampling
{
  const { attend, softmax, withTemperature, nucleus, drawMany } = await import('../src/explorers/attention-core.ts');
  const check = (name: string, ok: boolean) => { if (!ok) { console.log(`FAIL ${name}`); process.exit(1); } };
  const close = (a: number, b: number) => Math.abs(a - b) < 1e-9;
  check('softmax sums to one', close(softmax([1, 2, 3]).reduce((a, b) => a + b), 1));
  const a = attend([0, 0], [[1, 0], [0, 1], [5, 5]], 1, true);
  check('zero query attends evenly over visible keys', close(a.weights[0], 0.5) && close(a.weights[1], 0.5) && a.weights[2] === 0);
  const b = attend([2, 0], [[1, 0], [0, 1]], 1, true);
  check('scores are scaled by root d', close(b.scores[0], 2 / Math.SQRT2));
  const P = withTemperature([2, 1, 0], 1);
  const cold = withTemperature([2, 1, 0], 0.1);
  check('low temperature sharpens', cold[0] > 0.99 && cold[0] > P[0]);
  const n = nucleus([0.5, 0.3, 0.15, 0.05], 0.8);
  check('nucleus keeps the smallest set reaching p', n.kept.join() === 'true,true,false,false' && close(n.probs[0], 0.625));
  const c = drawMany(n.probs, 1000, 3);
  check('draws never pick a cut token and add up', c[2] === 0 && c[3] === 0 && c[0] + c[1] === 1000 && c[0] > 550 && c[0] < 700);
  console.log('attention and sampling maths: ok');
}

// The attention captions make claims about their presets; keep them true.
{
  const { attend } = await import('../src/explorers/attention-core.ts');
  const share = (id: string) => {
    const p: any = explorers.attention.presets[id].params;
    const { weights } = attend(p.tokens[p.at].q.map((x: number) => x * p.sharp), p.tokens.map((t: any) => t.k), p.at, p.causal);
    return weights[1] + weights[5]; // cat + mat
  };
  if (share('default') <= 0.5 || share('sharp') <= 0.85) { console.log('FAIL attention captions no longer match presets'); process.exit(1); }
  console.log('attention captions: ok');
}

// ---------------------------------------------------------------- scaling
{
  const { loss, optimum, isoflop } = await import('../src/explorers/scaling-core.ts');
  const f = explorers.scaling.presets.default.params.fit;
  const fail = (m: string) => { console.log(`FAIL ${m}`); process.exit(1); };
  // The closed-form optimum is the minimum of the IsoFLOP curve
  for (const C of [1e20, 5.76e23, 3.8e25]) {
    const o = optimum(f, C); const best = Math.min(...isoflop(f, C, 1e7, 1e14, 2000).map((q) => q.L));
    if (Math.abs(o.L - best) > 1e-4 || best < o.L - 1e-9) fail(`scaling optimum at ${C}`);
  }
  // The fit ranks Chinchilla below Gopher, as the paper reports
  if (!(loss(f, 70e9, 1.4e12) < loss(f, 280e9, 300e9))) fail('chinchilla beats gopher under the fit');
  // Approach 3 Table A3 lists 10B parameters as optimal at 2.46e22 FLOPs. With the rounded published
  // constants the optimum lands about a quarter smaller; the explorer says so. Pin that known gap.
  const r = optimum(f, 2.46e22).N / 10e9;
  if (r < 0.7 || r > 0.85) fail(`scaling gap to table A3 changed: ${r}`);
  console.log('scaling maths: ok');
}

// ---------------------------------------------------------------- formatting
{
  const { fmtSI, fmtSci, fmtCount } = await import('../src/explorers/ui.tsx');
  const cases: [string, string][] = [[fmtSI(1e8), '100 M'], [fmtSI(280e9, 'B'), '280 GB'], [fmtSI(2.5e9), '2.5 G'], [fmtSI(1e9), '1 G'], [fmtSci(5.76e23), '5.76 × 10^23'], [fmtSci(1e20), '1 × 10^20'], [fmtCount(280e9), '280 billion'], [fmtCount(1.4e12), '1.4 trillion'], [fmtCount(15.6e12), '15.6 trillion']];
  for (const [got, want] of cases) if (got !== want) { console.log(`FAIL format: got ${got}, want ${want}`); process.exit(1); }
  console.log('formatting: ok');
}

// ---------------------------------------------------------------- preference tuning
{
  const { summary, policy } = await import('../src/explorers/rlhf-core.ts');
  const P: any = explorers.preference.presets;
  const rs = P.default.params.responses;
  const fail = (m: string) => { console.log(`FAIL ${m}`); process.exit(1); };
  const s = (id: string) => summary(rs, 10 ** P[id].params.logBeta), start = summary(rs, 1e9);
  if (Math.abs(policy(rs, 1e9)[0] - rs[0].ref) > 1e-6) fail('huge beta keeps the reference policy');
  if (!(s('default').quality > start.quality + 0.2)) fail('moderate penalty improves true quality');
  if (!(s('weak').reward > s('default').reward && s('weak').quality < start.quality)) fail('weak penalty: reward up, quality below start');
  if (!(Math.abs(s('strong').quality - start.quality) < 0.15)) fail('heavy penalty barely moves');
  console.log('preference tuning: ok');
}

// ---------------------------------------------------------------- benchmark noise
{
  const { se, Phi, flipChance, passAtK } = await import('../src/explorers/evalnoise-core.ts');
  const fail = (m: string) => { console.log(`FAIL ${m}`); process.exit(1); };
  if (Math.abs(Phi(1.96) - 0.975) > 1e-3 || Math.abs(Phi(0) - 0.5) > 1e-9) fail('normal cdf');
  if (Math.abs(1.96 * se(0.5, 164) - 0.0765) > 1e-3) fail('humaneval-sized error bar');
  const P: any = explorers.evalnoise.presets;
  const f = (id: string) => { const q = P[id].params; return flipChance(q.pa, q.pb, q.n, q.rho).p; };
  if (f('default') < 0.28 || f('default') > 0.36) fail(`small test flips about a third: ${f('default')}`);
  if (f('thousand') < 0.1 || f('thousand') > 0.15) fail(`thousand flips about one in eight: ${f('thousand')}`);
  if (f('large') > 0.001 || f('paired') >= f('thousand')) fail('large and paired');
  // Chen et al. (2021): pass@k with n samples, c correct; pass@1 is c/n
  if (Math.abs(passAtK(200, 10, 1) - 0.05) > 1e-12 || Math.abs(passAtK(200, 10, 10) - 0.4085) > 1e-3) fail('pass@k');
  console.log('benchmark noise: ok');
}

// ---------------------------------------------------------------- roofline
{
  const { matmul, roofline } = await import('../src/explorers/roofline-core.ts');
  const fail = (m: string) => { console.log(`FAIL ${m}`); process.exit(1); };
  const peak = 989e12, bw = 3.35e12;
  const big = roofline(matmul(4096, 4096, 4096, 2), peak, bw);
  const dec = roofline(matmul(1, 4096, 4096, 2), peak, bw);
  if (Math.abs(big.I - 4096 / 3) > 1e-6 || big.bound !== 'compute') fail('square matmul intensity is n/3 for 2-byte numbers');
  if (dec.bound !== 'memory' || Math.abs(dec.I - 1) > 0.01 || Math.abs(dec.t - 4096 * 4096 * 2 / bw) / dec.t > 0.01) fail('decode matvec is memory-bound at about one FLOP per byte');
  if (Math.abs(big.ridge - 295.2) > 0.1) fail('H100 ridge point');
  const P: any = explorers.roofline.presets;
  const at = (id: string) => { const q = P[id].params, f = q.gpu.formats[q.fmt]; const r = roofline(matmul(q.M, q.N, q.K, f.bytes), f.peakTflops.value * 1e12, q.gpu.bandwidthTBs.value * 1e12); return r.I / r.ridge; };
  if (Math.abs(at('fp8') / at('default') - 1) > 0.01) fail('fp8 doubles intensity and ridge together, as its caption says');
  console.log('roofline: ok');
}

// ---------------------------------------------------------------- power budget
{
  const { powerBudget } = await import('../src/explorers/power-core.ts');
  const P: any = explorers.power.presets;
  const run = (id: string) => { const q = P[id].params; return powerBudget({ gpus: q.gpus, serverKW: q.serverKW.value, load: q.load, perRack: q.perRack, pue: q.pue, centsPerKWh: q.price.value }); };
  const fail = (m: string) => { console.log(`FAIL ${m}`); process.exit(1); };
  if (!(run('llama').facilityKW > 10000)) fail('llama preset: well over ten megawatts');
  const a = run('llama').overheadKW, b = run('inefficient').overheadKW;
  if (Math.abs(a / 1000 - 1.5) > 0.1 || Math.abs(b / 1000 - 9) > 0.2 || Math.abs(b / a - 6) > 0.1) fail(`overhead about 1.5 MW to 9 MW, sixfold: ${a} ${b}`);
  console.log('power budget: ok');
}

// ---------------------------------------------------------------- parallelism planner
{
  const { plan } = await import('../src/explorers/parallel-core.ts');
  const P: any = explorers.parallel.presets;
  const run = (id: string) => { const q = P[id].params; return plan({ params: q.model.params.value, gpus: q.gpus, tp: q.tp, pp: q.pp, v: q.v, shard: q.shard, seqs: q.seqs.value, bytesPerElement: q.bytesPerElement, linkGBs: q.link.value, tflops: q.tflops.value, tokens: q.seqs.value * q.seqLen.value }); };
  const fail = (m: string) => { console.log(`FAIL ${m}`); process.exit(1); };
  const l = run('default'), rep = run('replicate'), z = run('zero'), b = run('bubble'), w = run('wide');
  if (!l.ok || l.dp !== 64 || l.micro !== 32 || l.memGB > 80) fail(`llama layout: dp 64, 32 micro-batches, fits ${JSON.stringify(l)}`);
  if (rep.memGB < 1000) fail('replicate: thousands of gigabytes per GPU');
  if (z.memGB > 80 || Math.abs(z.commS / z.computeS - 1) > 0.25) fail(`zero: fits, traffic about as long as compute ${z.commS} ${z.computeS}`);
  if (Math.abs(b.bubble - 15 / 32) > 1e-9 || b.bubble < 0.4 || b.bubble > 0.5) fail('bubble: nearly half');
  if (!w.crossesServer || l.crossesServer) fail('wide crosses a server, llama does not');
  // Llama 3 Table 4 check: 16M tokens per batch, 32 sequences per data-parallel group
  if (l.micro * 64 * 8192 !== 2 ** 24) fail('batch is 16M tokens');
  console.log('parallelism planner: ok');
}

// ---------------------------------------------------------------- serving
{
  const { serve } = await import('../src/explorers/serve-core.ts');
  const P: any = explorers.serving.presets;
  const run = (id: string) => { const q = P[id].params, g = q.gpu; return serve(q.models[q.model], { gpus: q.gpus, memGB: g.memGB.value, bwTBs: g.bwTBs.value, peakTflops: g.peakTflops.value, weightBytes: q.weightBytes, kvBytes: q.kvBytes, context: q.context, batch: q.batch }); };
  const fail = (m: string) => { console.log(`FAIL ${m}`); process.exit(1); };
  const one = run('default'), b = run('batch'), full = run('full'), long = run('long'), big = run('big'), f8 = run('fp8');
  if (one.bound !== 'memory' || Math.abs(one.weights / 1e9 - 16) > 0.5 || Math.abs(one.perUser - 200) > 10) fail('one user: 16 GB, about 200 tokens per second, memory-bound');
  if (Math.abs(one.memS / one.compS - 300) > 30) fail(`one user: memory about three hundred times arithmetic ${one.memS / one.compS}`);
  if (one.kvPerSeq / 4096 !== 131072) fail('Llama 3 8B KV cache is 131,072 bytes per token');
  if (!b.fits || Math.abs(b.total / one.total - 21) > 1.5 || Math.abs(one.perUser / b.perUser - 3) > 0.2 || Math.abs(b.total - 4250) > 50 || Math.abs(b.perUser - 66) > 1) fail('batch: about twentyfold total, three times slower each, 4,250 and 66');
  if (full.fits || full.maxBatch !== 119) fail('full: does not fit, at most 119');
  if (!(long.kv > long.weights) || Math.abs(long.kv / 1e9 - 17.2) > 0.1) fail('long: KV cache larger than the weights, about 17 GB');
  if (big.fitsWeights || Math.abs(big.weights / 1e9 - 810) > 5) fail('405B BF16 does not fit on eight GPUs');
  if (!f8.fits) fail('405B FP8 fits with a batch of sixteen');
  console.log('serving: ok');
}

// ---------------------------------------------------------------- speculative decoding
{
  const { expectedTokens, speedup, opsFactor } = await import('../src/explorers/spec-core.ts');
  const P: any = explorers.speculative.presets;
  const fail = (m: string) => { console.log(`FAIL ${m}`); process.exit(1); };
  const s = (id: string) => { const q = P[id].params; return { e: expectedTokens(q.alpha, q.gamma), s: speedup(q.alpha, q.gamma, q.c), o: opsFactor(q.alpha, q.gamma, q.c) }; };
  const d = s('default'), poor = s('poor'), slow = s('slow');
  if (Math.abs(d.e - 3.6) > 0.05 || Math.abs(d.s - 3.2) > 0.05) fail('default: 3.6 tokens per run, 3.2 times (Table 4 expected 3.2)');
  if (Math.abs(speedup(0.8, 7, 0.04) - 3.3) > 0.05) fail('Table 4 row two: expected 3.3');
  if (Math.abs(slow.s - 2.5) > 0.05) fail('Table 4 row three: expected 2.5');
  if (!(poor.s < 2 && poor.o > 3.9 && poor.o < 4.2)) fail('poor draft: under twice as fast for about four times the arithmetic');
  if (expectedTokens(0, 5) !== 1 || expectedTokens(1, 5) !== 6) fail('limits: no accepted guesses gives one token, all accepted gives gamma + 1');
  console.log('speculative decoding: ok');
}

// ---------------------------------------------------------------- cost and energy per token
{
  const { tokenCost } = await import('../src/explorers/tokencost-core.ts');
  const fail = (m: string) => { console.log(`FAIL ${m}`); process.exit(1); };
  const run = (ex: string, id: string) => { const q: any = (explorers as any)[ex].presets[id].params, g = q.gpu; return tokenCost(q.models[q.model], { gpus: q.gpus, memGB: g.memGB.value, bwTBs: g.bwTBs.value, peakTflops: g.peakTflops.value, weightBytes: q.weightBytes, kvBytes: q.kvBytes, context: q.context, batch: q.batch, pricePerGpuHour: q.price.value, busy: q.busy, gpuKW: q.serverKW.value / 8 * q.load, pue: q.pue.value, tokensPerAnswer: q.tokensPerAnswer }); };
  const d = run('tokencost', 'default'), a = run('tokencost', 'alone'), b = run('tokencost', 'big');
  if (!(d.perMillion < 1) || Math.abs(d.perMillion - 0.26) > 0.01) fail('default: well under a dollar, about 0.26');
  if (Math.abs(a.perMillion / d.perMillion - 20) > 2) fail('alone: about twenty times more');
  if (!b.fits || Math.abs(b.perMillion - 9) > 0.5) fail('big: about 9 dollars per million');
  if (Math.abs(15.6e12 * b.perMillion / 1e6 / 1e6 - 140) > 5) fail('serving 15.6T tokens costs about 140 million');
  const e = run('answerenergy', 'default'), ea = run('answerenergy', 'alone'), eb = run('answerenergy', 'big');
  if (!(e.whPerAnswer > 0.01 && e.whPerAnswer < 0.1)) fail('energy default: a few hundredths of a watt-hour');
  if (Math.abs(ea.whPerAnswer / e.whPerAnswer - 21) > 2) fail('energy alone: about twentyfold');
  if (!(eb.whPerAnswer > 1 && eb.whPerAnswer / 0.24 > 3)) fail('energy big: over a watt-hour, several times 0.24');
  console.log('token cost and energy: ok');
}

// ---------------------------------------------------------------- superposition
{
  const { superposition } = await import('../src/explorers/superposition-core.ts');
  const fail = (m: string) => { console.log(`FAIL ${m}`); process.exit(1); };
  const P: any = (explorers as any).superposition.presets;
  const r = (id: string) => superposition(P[id].params);
  if (Math.abs(r('sparse').sigma - r('default').sigma) > 1e-12 || Math.abs(r('sparse').falsePerInput - 2.3) > 0.1) fail('sparse: same spread, about two false features per input');
  if (!(r('dense').falseAlarm > 0.2)) fail('dense: interference swamps the signal');
  if (!(r('wide').falsePerInput < 0.01)) fail('wide: almost no mistakes');
  if (Math.abs(Math.sqrt(2 / (Math.PI * 4096)) - 0.012) > 0.0005 || Math.abs(Math.sqrt(30 / 4096) - 0.09) > 0.005) fail('chapter calc: 0.012 and 0.09');
  // mean squared cosine of random unit vectors is 1/d: Monte Carlo check
  let seed = 7; const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const d = 32; let acc = 0; const N = 4000;
  for (let i = 0; i < N; i++) { const u = Array.from({ length: d }, gauss), v = Array.from({ length: d }, gauss); const dot = u.reduce((s, x, j) => s + x * v[j], 0); const nu = Math.hypot(...u), nv = Math.hypot(...v); acc += (dot / nu / nv) ** 2; }
  if (Math.abs(acc / N - 1 / d) > 0.004) fail(`mean squared cosine ${acc / N} vs ${1 / d}`);
  console.log('superposition: ok');
}
