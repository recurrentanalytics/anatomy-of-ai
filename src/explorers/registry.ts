// Registry of explorers and their named presets. Pure data: imported by the content build
// (to validate embeds, lint every string and check every `cite`) and by the app.
//
// Conventions the build enforces:
// - Any string with a space anywhere in a definition is linted like prose (citations, dashes).
// - A factual number lives in an object { value, cite } where cite is a source key, 'derived' or 'assume'.
// - Strings in fields whose name ends in "Md" are Markdown and are rendered to HTML at build time.
import type { ExplorerDef } from './types.ts';

export type Cited = { value: number; cite: string };

// ---------------------------------------------------------------- number formats
export type NumberFormatParams = { input: string; intRange?: number };

const numberFormat: ExplorerDef<NumberFormatParams> = {
  title: 'Number-format lab',
  chapter: 'foundations',
  summary: 'Type any number and see the bits each format would store, the value that comes back, and the error.',
  leavesOut:
    'Real hardware adds rounding modes, scaling factors per block of numbers, and special handling of overflow that varies by chip and library. Integer formats here use one scale for the whole tensor, the simplest scheme.',
  presets: {
    default: { label: 'Pi', caption: 'Pi in seven formats. Fewer mantissa bits keep fewer correct digits.', params: { input: '3.14159265', intRange: 4 } },
    'one-tenth': {
      label: 'One tenth',
      caption: 'One tenth has no exact binary form, so every format stores a nearby value instead [@derived].',
      params: { input: '0.1' },
    },
    'tiny-gradient': {
      label: 'A tiny gradient',
      caption:
        'A value of the size gradients often reach. FP16 cannot hold anything below about $6 \\times 10^{-8}$ and rounds it to zero, while BF16 keeps the exponent range of FP32 [@kalamkar2019].',
      params: { input: '0.00000001' },
    },
    'big-activation': {
      label: 'A large activation',
      caption:
        'FP16 overflows above about 65,500 [@kalamkar2019]. E4M3, the FP8 format meant for weights and activations, tops out at 448 [@micikevicius2022-fp8].',
      params: { input: '70000' },
    },
    'int4-weight': {
      label: 'An INT4 weight',
      caption:
        'A weight from a tensor whose largest value is one. INT4 keeps only sixteen levels, so it snaps to the nearest one; the error is large but often tolerable for weights.',
      params: { input: '0.37', intRange: 1 },
    },
  },
};

// ---------------------------------------------------------------- magnitude ladder
export type LadderItem = { label: string; value: number; cite: string; note?: string };
export type LadderParams = { category: string; categories: Record<string, { unit: string; title: string; items: LadderItem[] }> };

const ladderCategories: LadderParams['categories'] = {
  flops: {
    title: 'Arithmetic',
    unit: 'floating-point operations (FLOPs)',
    items: [
      { label: 'One multiply and one add', value: 2, cite: 'derived' },
      { label: 'One token through Llama 3 8B, forward pass', value: 1.6e10, cite: 'derived', note: 'about two FLOPs per parameter per token, as Kaplan and others estimate' },
      { label: 'One H100 for one second at the rate Llama 3 training achieved', value: 4e14, cite: 'llama3-2024' },
      { label: 'Training GPT-3 175B', value: 3.14e23, cite: 'brown2020-gpt3' },
      { label: 'Training Llama 3 405B', value: 3.8e25, cite: 'llama3-2024' },
    ],
  },
  bytes: {
    title: 'Memory',
    unit: 'bytes',
    items: [
      { label: 'One BF16 number', value: 2, cite: 'kalamkar2019' },
      { label: 'KV cache for one token of Llama 3 8B in BF16', value: 131072, cite: 'derived' },
      { label: 'Llama 3 8B weights in BF16', value: 1.6e10, cite: 'derived' },
      { label: 'Memory on one H100 SXM', value: 8e10, cite: 'nvidia-h100-page' },
      { label: 'Llama 3 405B weights in BF16', value: 8.1e11, cite: 'derived' },
    ],
  },
  watts: {
    title: 'Power',
    unit: 'watts',
    items: [
      { label: 'One H100 SXM at its maximum rated power', value: 700, cite: 'nvidia-h100-page' },
      { label: 'The eight GPUs of one Llama 3 training server', value: 5600, cite: 'derived' },
      { label: 'The GPUs alone of a cluster of 16,384 H100s, the largest Llama 3 configuration [@llama3-2024]', value: 1.15e7, cite: 'derived', note: 'excludes CPUs, network, storage and cooling' },
    ],
  },
  tokens: {
    title: 'Text',
    unit: 'tokens',
    items: [
      { label: 'One English word, roughly', value: 1.33, cite: 'openai-tokens-help' },
      { label: 'Training data of GPT-3', value: 3e11, cite: 'brown2020-gpt3' },
      { label: 'Training data of Chinchilla', value: 1.4e12, cite: 'hoffmann2022-chinchilla' },
      { label: 'Training data of DeepSeek-V3', value: 1.48e13, cite: 'deepseek-v3-2024' },
      { label: 'Training data of Llama 3 405B', value: 1.56e13, cite: 'llama3-2024' },
    ],
  },
  dollars: {
    title: 'Money',
    unit: 'US dollars',
    items: [
      { label: 'One H800 GPU hour, at the rental price DeepSeek assumed', value: 2, cite: 'deepseek-v3-2024' },
      { label: 'The final DeepSeek-V3 training run, at that price', value: 5.576e6, cite: 'deepseek-v3-2024', note: 'excludes prior research and ablation experiments, by the report’s own statement' },
    ],
  },
};

const ladder: ExplorerDef<LadderParams> = {
  title: 'Magnitude ladder',
  chapter: 'foundations',
  summary: 'Quantities from across the atlas on one logarithmic scale, where each step to the right is ten times bigger.',
  leavesOut:
    'Each point is a single published or calculated figure, not a range. Training figures are for the final run only. Power figures count chips, not whole buildings.',
  presets: {
    default: { label: 'Arithmetic', caption: 'From one multiply and add to the training of a frontier model of its day {as of 2026-12}.', params: { category: 'flops', categories: ladderCategories } },
    bytes: { label: 'Memory', caption: 'From one number to the weights of a large model.', params: { category: 'bytes', categories: ladderCategories } },
    watts: { label: 'Power', caption: 'From one chip to the chips of a training cluster.', params: { category: 'watts', categories: ladderCategories } },
    tokens: { label: 'Text', caption: 'From one word to a training set.', params: { category: 'tokens', categories: ladderCategories } },
    dollars: { label: 'Money', caption: 'What one widely quoted training cost does and does not include.', params: { category: 'dollars', categories: ladderCategories } },
  },
};

// ---------------------------------------------------------------- token journey
export type ModelConfig = {
  label: string; layers: Cited; dModel: Cited; ffn: Cited; heads: Cited; kvHeads: Cited; vocab: Cited;
};
export type JourneyParams = {
  model: string;
  context: number;
  batch: number;
  stage: string;
  models: Record<string, ModelConfig>;
  gpu: { label: string; memoryGB: Cited; bandwidthTBs: Cited; tdpW: Cited; bf16SparseTflops: Cited };
  stages: { id: string; title: string; chapter: string }[];
};

const L3 = 'llama3-2024';
const llamaModels: Record<string, ModelConfig> = {
  'llama3-8b': { label: 'Llama 3 8B', layers: { value: 32, cite: L3 }, dModel: { value: 4096, cite: L3 }, ffn: { value: 14336, cite: L3 }, heads: { value: 32, cite: L3 }, kvHeads: { value: 8, cite: L3 }, vocab: { value: 128000, cite: L3 } },
  'llama3-70b': { label: 'Llama 3 70B', layers: { value: 80, cite: L3 }, dModel: { value: 8192, cite: L3 }, ffn: { value: 28672, cite: L3 }, heads: { value: 64, cite: L3 }, kvHeads: { value: 8, cite: L3 }, vocab: { value: 128000, cite: L3 } },
  'llama3-405b': { label: 'Llama 3 405B', layers: { value: 126, cite: L3 }, dModel: { value: 16384, cite: L3 }, ffn: { value: 53248, cite: L3 }, heads: { value: 128, cite: L3 }, kvHeads: { value: 8, cite: L3 }, vocab: { value: 128000, cite: L3 } },
};
const H = 'nvidia-h100-page';
const journeyBase = {
  models: llamaModels,
  gpu: { label: 'H100 SXM', memoryGB: { value: 80, cite: H }, bandwidthTBs: { value: 3.35, cite: H }, tdpW: { value: 700, cite: H }, bf16SparseTflops: { value: 1979, cite: H } },
  stages: [
    { id: 'tokens', title: 'Text becomes tokens', chapter: 'data-and-tokens' },
    { id: 'embed', title: 'Tokens become vectors', chapter: 'transformer' },
    { id: 'layers', title: 'Through the layers', chapter: 'transformer' },
    { id: 'sample', title: 'Choosing the next token', chapter: 'transformer' },
    { id: 'kv', title: 'Remembering: the KV cache', chapter: 'inference' },
    { id: 'gpu', title: 'Inside the GPU', chapter: 'gpu' },
    { id: 'power', title: 'The power behind it', chapter: 'energy' },
  ],
};

const journey: ExplorerDef<JourneyParams> = {
  title: 'Follow a token',
  chapter: 'follow-a-token',
  summary: 'Pick a model and a context length, then step through what happens to one token, with the sizes and times worked out from published configurations.',
  leavesOut:
    'Times are lower bounds from memory bandwidth alone: real systems add kernel launches, network hops, queueing and imperfect overlap. Parameter counts ignore normalisation weights and assume separate input and output embedding matrices. The model is one open model with a published design; commercial chat models are larger and mostly undisclosed.',
  presets: {
    default: { label: 'Llama 3 8B', caption: 'The small open model used throughout the chapter, on one H100.', params: { model: 'llama3-8b', context: 1000, batch: 1, stage: 'tokens', ...journeyBase } },
    'kv-long': { label: 'A long conversation', caption: 'The same model holding a long context, where the KV cache starts to rival the weights.', params: { model: 'llama3-8b', context: 128000, batch: 1, stage: 'kv', ...journeyBase } },
    'gpu-bound': { label: 'Why one user is slow', caption: 'One token at a time, the GPU spends its time reading weights, not doing arithmetic.', params: { model: 'llama3-8b', context: 1000, batch: 1, stage: 'gpu', ...journeyBase } },
    batched: { label: 'Many users at once', caption: 'Serving many requests together shares each read of the weights between them.', params: { model: 'llama3-8b', context: 1000, batch: 64, stage: 'gpu', ...journeyBase } },
    'big-model': { label: 'Llama 3 405B', caption: 'The largest model in the Llama 3 paper does not fit on one GPU at all [@llama3-2024].', params: { model: 'llama3-405b', context: 1000, batch: 1, stage: 'gpu', ...journeyBase } },
  },
};

export const explorers: Record<string, ExplorerDef<any>> = {
  'number-format': numberFormat,
  'magnitude-ladder': ladder,
  'token-journey': journey,
};
