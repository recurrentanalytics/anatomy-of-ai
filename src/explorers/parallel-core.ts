// Parallelism planner: model-state memory per GPU, pipeline bubble, data-parallel traffic.
// Memory follows ZeRO section 3.1 (16 bytes per parameter for mixed-precision Adam) and its three
// sharding stages; the bubble is Narayanan et al. (2021) eq. for the interleaved 1F1B schedule;
// traffic follows ZeRO section 7 (an all-reduce moves 2 Psi, full sharding 3 Psi) with the ring factor (d-1)/d.

export type Shard = 'none' | 'os+g' | 'full';

export type PlanIn = {
  params: number;        // parameters in the model
  gpus: number;
  tp: number;            // tensor-parallel size
  pp: number;            // pipeline-parallel size
  v: number;             // pipeline stages per GPU (interleaving)
  shard: Shard;
  seqs: number;          // sequences in a global batch
  bytesPerElement: number; // bytes per gradient or weight element on the wire
  linkGBs: number;       // network bandwidth per GPU, GB/s
  tflops: number;        // achieved throughput per GPU, TFLOP/s
  tokens: number;        // tokens in a global batch
};

export type Plan = {
  ok: boolean;
  problem?: string;
  dp: number;
  local: number;         // parameters held per GPU before data-parallel sharding
  memGB: number;         // model-state memory per GPU
  micro: number;         // micro-batches per pipeline (one sequence each)
  bubble: number;        // idle time as a share of ideal compute time
  trafficGB: number;     // data-parallel traffic per GPU per step
  commS: number;         // that traffic at the link speed
  computeS: number;      // ideal compute time per step
  crossesServer: boolean;
};

export function stateBytesPerParam(shard: Shard, dp: number) {
  if (shard === 'none') return 16;
  if (shard === 'os+g') return 2 + 14 / dp;
  return 16 / dp;
}

export function plan(p: PlanIn): Plan {
  const dp = p.gpus / (p.tp * p.pp);
  const base = { dp, local: 0, memGB: 0, micro: 0, bubble: 0, trafficGB: 0, commS: 0, computeS: 0, crossesServer: p.tp > 8 };
  if (!Number.isInteger(dp) || dp < 1) return { ...base, ok: false, problem: 'The GPUs do not divide evenly into tensor and pipeline groups.' };
  const micro = p.seqs / dp;
  if (micro < 1) return { ...base, ok: false, problem: 'There are more data-parallel copies than sequences in a batch, so some copies would have nothing to do.' };
  const local = p.params / (p.tp * p.pp);
  const memGB = (local * stateBytesPerParam(p.shard, dp)) / 1e9;
  const bubble = p.pp > 1 ? (p.pp - 1) / (p.v * micro) : 0;
  const volume = p.shard === 'full' ? 3 : 2;
  const trafficGB = dp > 1 ? (volume * local * p.bytesPerElement * (dp - 1)) / dp / 1e9 : 0;
  const commS = trafficGB / p.linkGBs;
  const computeS = (6 * p.params * p.tokens) / (p.gpus * p.tflops * 1e12);
  return { ok: true, dp, local, memGB, micro, bubble, trafficGB, commS, computeS, crossesServer: p.tp > 8 };
}
