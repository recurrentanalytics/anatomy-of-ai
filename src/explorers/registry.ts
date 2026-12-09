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


// ---------------------------------------------------------------- tiny network
const tinyNetwork: ExplorerDef<any> = {
  title: 'A tiny network, trained in your browser',
  chapter: 'neural-networks',
  summary: 'A small network learns to separate two classes of points. Change its width, depth and activation function and watch what it can and cannot learn.',
  leavesOut:
    'Real models have billions of weights, learn from text rather than points on a plane, and train on batches drawn from far more data than they can memorise. Accuracy here is measured on the training points themselves, so it says nothing about generalisation.',
  presets: {
    default: { label: 'Opposite corners', caption: 'A small network with a ReLU hidden layer learns the XOR pattern, which no straight line can separate.', params: { data: 'xor', hidden: [8], activation: 'relu', lr: 0.03, steps: 0 } },
    'linear-fails': { label: 'No activation', caption: 'The same network with the activation function removed. However many neurons it has, it can only draw a straight boundary.', params: { data: 'xor', hidden: [8], activation: 'linear', lr: 0.03, steps: 0 } },
    'too-small': { label: 'Too few neurons', caption: 'Two neurons are not enough for two interleaved spirals. The network finds the best rough boundary it can.', params: { data: 'spiral', hidden: [2], activation: 'tanh', lr: 0.03, steps: 0 } },
    'deep-spiral': { label: 'Deeper and wider', caption: 'Three hidden layers of sixteen neurons can bend the boundary around the spirals, given enough steps.', params: { data: 'spiral', hidden: [16, 16, 16], activation: 'relu', lr: 0.01, steps: 0 } },
  },
};

// ---------------------------------------------------------------- descent
const descentExplorer: ExplorerDef<any> = {
  title: 'Gradient descent on a surface',
  chapter: 'training',
  summary: 'An optimiser walks downhill on a loss surface with two parameters. Change the learning rate, the optimiser and the shape of the surface.',
  leavesOut:
    'Real loss surfaces have billions of dimensions, and the gradient at each step is estimated from a random batch of data, so it is noisy. Two dimensions can show steepness, curvature and saddles, but not the sheer number of directions a real model can move in.',
  presets: {
    default: { label: 'A good step size', caption: 'Plain gradient descent on a round bowl, with a learning rate small enough to be stable.', params: { surface: 'bowl', optimiser: 'sgd', lr: 0.1, steps: 40 } },
    'too-small': { label: 'Too timid', caption: 'A tiny learning rate is safe but makes almost no progress in the same number of steps.', params: { surface: 'bowl', optimiser: 'sgd', lr: 0.005, steps: 40 } },
    'too-big': { label: 'Too bold', caption: 'On this bowl, any learning rate above one overshoots further at every step and diverges [@derived].', params: { surface: 'bowl', optimiser: 'sgd', lr: 1.05, steps: 40 } },
    zigzag: { label: 'A narrow valley', caption: 'In a long narrow valley, plain descent bounces between the steep walls while creeping along the shallow floor.', params: { surface: 'valley', optimiser: 'sgd', lr: 0.45, steps: 60 } },
    momentum: { label: 'Momentum', caption: 'Momentum accumulates past gradients, so the bounces cancel and progress along the floor builds up.', params: { surface: 'valley', optimiser: 'momentum', lr: 0.05, steps: 60 } },
    adam: { label: 'Adam', caption: 'Adam divides each step by a running estimate of the gradient size in that direction, so steep and shallow directions move at similar speeds [@kingma2015-adam].', params: { surface: 'banana', optimiser: 'adam', lr: 0.05, steps: 300 } },
  },
};

// ---------------------------------------------------------------- backprop
const backprop: ExplorerDef<any> = {
  title: 'Backpropagation, one step at a time',
  chapter: 'training',
  summary: 'A model with one weight and one bias, its loss computed forward and its gradients computed backward, node by node.',
  leavesOut:
    'A real network repeats exactly these local rules, but over billions of weights at once, with matrices in place of single numbers, and averaged over a batch of examples.',
  presets: {
    default: { label: 'One example', caption: 'Input two, weight one half, bias one, target three [@assume]. One update with learning rate one tenth lands exactly on the target [@derived].', params: { x: 2, w: 0.5, b: 1, y: 3, lr: 0.1, step: 0 } },
    backward: { label: 'Jump to backward', caption: 'The forward pass is done. Follow the gradient back from the loss to each input.', params: { x: 2, w: 0.5, b: 1, y: 3, lr: 0.1, step: 4 } },
  },
};

// ---------------------------------------------------------------- memory
const memoryBase = {
  models: llamaModels,
  gpuGB: { value: 80, cite: 'nvidia-h100-page' },
  sources: { optimiser: 'rajbhandari2020-zero', activations: 'korthikanti2022' },
  seq: 4096, microBatch: 1, recompute: false, weightBytes: 2, context: 8192, batch: 1, kvBytes: 2,
};
const memory: ExplorerDef<any> = {
  title: 'Memory calculator',
  chapter: 'training',
  summary: 'How many bytes it takes to train or to serve a model: weights, gradients, optimiser state, activations and the KV cache.',
  leavesOut:
    'The activation formula was derived for a standard GPT layer with a four-times-wide feed-forward block and one key and value head per query head [@korthikanti2022]; Llama 3 differs on both, so treat activations as an estimate. Real systems also need workspace buffers, suffer memory fragmentation, and split all of this across many GPUs, which the chapter on distributed training covers.',
  presets: {
    default: { label: 'Training Llama 3 8B', caption: 'Mixed-precision Adam needs sixteen bytes per parameter before a single activation is stored [@rajbhandari2020-zero].', params: { ...memoryBase, mode: 'train', model: 'llama3-8b' } },
    recompute: { label: 'With recomputation', caption: 'Storing only each layer’s input and recomputing the rest shrinks activations enormously, at a cost of extra computation [@korthikanti2022].', params: { ...memoryBase, mode: 'train', model: 'llama3-8b', recompute: true } },
    'train-405b': { label: 'Training Llama 3 405B', caption: 'The weights, gradients and optimiser state alone of the largest Llama 3 model need many terabytes [@derived].', params: { ...memoryBase, mode: 'train', model: 'llama3-405b', recompute: true } },
    'infer-8b': { label: 'Serving Llama 3 8B', caption: 'For inference only the weights and the KV cache remain.', params: { ...memoryBase, mode: 'infer', model: 'llama3-8b' } },
    'infer-70b-int4': { label: 'Llama 3 70B in four bits', caption: 'Four-bit weights bring a large model within reach of far fewer GPUs, if the quality loss is acceptable.', params: { ...memoryBase, mode: 'infer', model: 'llama3-70b', weightBytes: 0.5 } },
  },
};

// ---------------------------------------------------------------- tokenizer
const tokenizer: ExplorerDef<any> = {
  title: 'A tokenizer you can train',
  chapter: 'data-and-tokens',
  summary: 'Byte pair encoding learned from a few paragraphs of English. Move the slider to add merges one at a time and watch text fall into fewer, longer tokens.',
  leavesOut:
    'Real tokenizers learn from billions of characters, so their vocabularies hold common words in many languages, code and numbers. They also work on bytes rather than characters, so any text at all can be encoded; here a character never seen in training simply becomes its own token. Production tokenizers add rules this one lacks, such as how to split runs of digits.',
  presets: {
    default: { label: 'A hundred merges', caption: 'Common pieces of English such as “·the” and “·and” have become single tokens; rarer words are still split.', params: { merges: 100, sample: 'english' } },
    characters: { label: 'No merges', caption: 'With no merges, every character is a token. Nothing is lost, but sequences are long.', params: { merges: 0, sample: 'english' } },
    'all-merges': { label: 'Every merge', caption: 'The tokenizer keeps merging until no pair of tokens repeats in its training text. Familiar words become one token each.', params: { merges: 1000, sample: 'english' } },
    german: { label: 'Another language', caption: 'The same tokenizer on German. It learned from English, so German words break into many small pieces and cost more tokens per character.', params: { merges: 1000, sample: 'german' } },
    numbers: { label: 'Numbers', caption: 'The training text has no digits at all, so every digit is its own token. How a tokenizer splits numbers affects how well a model can do arithmetic.', params: { merges: 1000, sample: 'numbers' } },
  },
};

// ---------------------------------------------------------------- attention
const attTokens = [
  { t: 'The', k: [-0.5, -0.6], q: [0.2, 0.2] },
  { t: 'cat', k: [1.0, 0.3], q: [0.2, 0.9] },
  { t: 'sat', k: [0.1, 1.0], q: [1.2, -0.3] },
  { t: 'on', k: [-0.7, -0.1], q: [0.2, 0.2] },
  { t: 'the', k: [-0.6, -0.4], q: [0.2, 0.2] },
  { t: 'mat', k: [0.9, 0.1], q: [0.2, 0.9] },
  { t: 'and', k: [-0.2, -0.7], q: [0.2, 0.2] },
  { t: 'it', k: [0.3, -0.2], q: [1.0, 0.3] },
];
const attention: ExplorerDef<any> = {
  title: 'Attention, by hand',
  chapter: 'transformer',
  summary: 'One attention head over one short sentence. Each word has a key, and the word doing the looking has a query; their dot products decide how much of each word it takes in.',
  leavesOut:
    'The vectors here have two numbers each and were set by hand so the picture is readable. In a trained model they have dozens to hundreds of numbers per head, are computed from each token’s vector by learned matrices, and no one chooses what a head looks for. A real layer also runs many heads side by side, and the values are vectors of their own, not shown here.',
  presets: {
    default: { label: 'Looking for a noun', caption: 'The query of “it” points the same way as the keys of the nouns, so most of its attention goes to “cat” and “mat”. Attention alone cannot tell which one “it” means; that takes more layers and more context.', params: { tokens: attTokens, at: 7, sharp: 2, causal: true } },
    flat: { label: 'No preference', caption: 'With the query set to zero every score is zero, and attention spreads evenly over every word it is allowed to see.', params: { tokens: attTokens, at: 7, sharp: 0, causal: true } },
    sharp: { label: 'A strong query', caption: 'Scaling the query up makes the scores more extreme. Weak matches fade to almost nothing and the best matches take nearly all the weight.', params: { tokens: attTokens, at: 7, sharp: 5, causal: true } },
    mask: { label: 'The causal mask', caption: 'An early word can only look at itself and what came before. Untick the mask to see what it would do if it could read ahead, which a model generating text one token at a time never can.', params: { tokens: attTokens, at: 2, sharp: 2, causal: true } },
  },
};

// ---------------------------------------------------------------- sampling
const sampling: ExplorerDef<any> = {
  title: 'Choosing the next token',
  chapter: 'transformer',
  summary: 'A model’s scores for the next word, turned into probabilities. Temperature reshapes them and top-p cuts off the unlikely tail before one word is drawn at random.',
  leavesOut:
    'The scores are invented for illustration. A real model scores every token in its vocabulary, tens of thousands or more, and the tail of unlikely tokens is far longer than shown here, which is exactly why cutting it off matters.',
  presets: {
    default: { label: 'Plain sampling', caption: 'At temperature one with no cut-off, words are drawn in proportion to the model’s probabilities [@assume].', params: { prompt: 'The cat sat on the', words: ['mat', 'floor', 'sofa', 'chair', 'bed', 'roof', 'windowsill', 'keyboard', 'moon', 'banana'], logits: [4.0, 3.2, 2.9, 2.5, 2.2, 1.2, 1.0, 0.6, -1.0, -2.0], T: 1, topP: 1, draws: 100 } },
    cold: { label: 'Low temperature', caption: 'Dividing the scores by a small temperature exaggerates their differences, so the top word wins almost every time.', params: { prompt: 'The cat sat on the', words: ['mat', 'floor', 'sofa', 'chair', 'bed', 'roof', 'windowsill', 'keyboard', 'moon', 'banana'], logits: [4.0, 3.2, 2.9, 2.5, 2.2, 1.2, 1.0, 0.6, -1.0, -2.0], T: 0.3, topP: 1, draws: 100 } },
    hot: { label: 'High temperature', caption: 'A large temperature flattens the distribution, and unlikely words such as “moon” start to appear.', params: { prompt: 'The cat sat on the', words: ['mat', 'floor', 'sofa', 'chair', 'bed', 'roof', 'windowsill', 'keyboard', 'moon', 'banana'], logits: [4.0, 3.2, 2.9, 2.5, 2.2, 1.2, 1.0, 0.6, -1.0, -2.0], T: 1.8, topP: 1, draws: 100 } },
    nucleus: { label: 'Top-p', caption: 'Nucleus sampling keeps only the most likely words that together cover most of the probability, then renormalises them, so the long tail can never be drawn [@holtzman2020-nucleus].', params: { prompt: 'The cat sat on the', words: ['mat', 'floor', 'sofa', 'chair', 'bed', 'roof', 'windowsill', 'keyboard', 'moon', 'banana'], logits: [4.0, 3.2, 2.9, 2.5, 2.2, 1.2, 1.0, 0.6, -1.0, -2.0], T: 1.8, topP: 0.8, draws: 100 } },
  },
};

// ---------------------------------------------------------------- scaling laws
const CH = 'hoffmann2022-chinchilla';
const scalingBase = {
  fit: { E: 1.69, A: 406.4, B: 410.7, alpha: 0.34, beta: 0.28, cite: CH },
  models: [
    { label: 'GPT-3', N: 175e9, D: 300e9, cite: 'brown2020-gpt3', left: true },
    { label: 'Gopher', N: 280e9, D: 300e9, cite: CH },
    { label: 'Chinchilla', N: 70e9, D: 1.4e12, cite: CH },
    { label: 'Llama 3 405B', N: 405e9, D: 15.6e12, cite: L3 },
  ],
};
const scaling: ExplorerDef<any> = {
  title: 'Spending a compute budget',
  chapter: 'scaling-laws',
  summary: 'Pick a training budget and a model size. The Chinchilla fit predicts the loss, and the curve shows every other way the same budget could have been split between parameters and tokens.',
  leavesOut:
    'The formula was fitted to models trained on one dataset with one tokenizer, so its loss values do not transfer to other models: the dots for GPT-3 and Llama 3 show what the fit predicts, not what those models scored. Of the paper’s three methods, this fitted formula favours the smallest models and the most tokens [@hoffmann2022-chinchilla]. With the rounded constants the paper prints, its optimum also lands at models about a fifth to a quarter smaller than the paper’s own table for this method [@derived]. It also ignores what a model costs to run after training, and assumes every token is fresh, not repeated.',
  presets: {
    default: { label: 'Gopher’s budget', caption: 'Gopher spent its budget on a large model and relatively few tokens [@hoffmann2022-chinchilla]. The fit says a smaller model on more data would have reached a lower loss.', params: { ...scalingBase, logC: 23.76, N: 280e9 } },
    chinchilla: { label: 'Chinchilla', caption: 'Chinchilla used about the same compute with a quarter of the parameters and four times the data, and outperformed Gopher [@hoffmann2022-chinchilla].', params: { ...scalingBase, logC: 23.76, N: 70e9 } },
    'llama-405b': { label: 'Llama 3 405B', caption: 'Meta chose the size of its largest model with its own scaling-law fits [@llama3-2024], which do not match this formula exactly.', params: { ...scalingBase, logC: 25.58, N: 405e9 } },
    overtrained: { label: 'Small and long', caption: 'A small model trained on far more tokens than the fit recommends gives up some loss for its budget, but is much cheaper to run afterwards [@assume].', params: { ...scalingBase, logC: 23.86, N: 8e9 } },
  },
};

// ---------------------------------------------------------------- preference tuning
const prefBase = {
  prompt: 'My sourdough starter has stopped rising. What should I do?',
  responses: [
    { label: 'Short, correct answer', ref: 0.2, reward: 1.0, quality: 1.0 },
    { label: 'Detailed, correct answer', ref: 0.08, reward: 1.5, quality: 1.5 },
    { label: 'Vague answer', ref: 0.32, reward: 0, quality: 0 },
    { label: 'Off-topic ramble', ref: 0.25, reward: -1, quality: -1 },
    { label: 'Confident but wrong', ref: 0.1, reward: 0.6, quality: -1.5 },
    { label: 'Long, flattering, little content', ref: 0.05, reward: 2.2, quality: -0.3 },
  ],
};
const preference: ExplorerDef<any> = {
  title: 'Tuning towards a reward, on a leash',
  chapter: 'post-training',
  summary: 'A model chooses among six whole answers. Tuning shifts probability towards answers a reward model scores highly, held back by a penalty for moving far from the starting model.',
  leavesOut:
    'Every number here is invented to show the mechanism [@assume]. A real model chooses token by token among astronomically many possible answers, is updated by gradient steps rather than solved exactly, and nobody knows the true quality of its answers; that gap is the whole problem. The exact formula used here is the optimum that RLHF aims for and that DPO trains towards directly [@rafailov2023-dpo].',
  presets: {
    default: { label: 'A moderate penalty', caption: 'With a moderate penalty, probability moves towards the good answers and true quality improves.', params: { ...prefBase, logBeta: -0.15 } },
    weak: { label: 'Almost no penalty', caption: 'With almost no penalty, the model piles onto the answer the reward model overrates. Its score is highest and its true quality is worse than where it started.', params: { ...prefBase, logBeta: -1.3 } },
    strong: { label: 'A heavy penalty', caption: 'With a heavy penalty, the model barely moves from where it started, so it keeps its flaws.', params: { ...prefBase, logBeta: 1 } },
  },
};

// ---------------------------------------------------------------- benchmark noise
const evalnoise: ExplorerDef<any> = {
  title: 'How much a benchmark score can wobble',
  chapter: 'evaluation',
  summary: 'Two models with fixed true accuracy, measured on a test of a given size. The curves show how far each measured score can land from the truth, and how often the order comes out wrong.',
  leavesOut:
    'This treats each question as an independent draw from a larger pool, the standard assumption behind error bars [@miller2024-errorbars]. It ignores questions that come in related groups, which widens the error bars, and repeated sampling of answers, which can narrow them. It says nothing about whether the benchmark measures what you care about, which is usually the larger problem.',
  presets: {
    default: { label: 'A small coding test', caption: 'On a test the size of HumanEval, two models two points apart in true accuracy swap places almost a third of the time [@derived].', params: { n: 164, pa: 0.8, pb: 0.82, rho: 0 } },
    thousand: { label: 'A thousand questions', caption: 'With a thousand questions the error bars shrink, but a two-point gap still flips about one time in eight [@derived].', params: { n: 1000, pa: 0.8, pb: 0.82, rho: 0 } },
    large: { label: 'An MMLU-sized test', caption: 'With fourteen thousand questions, a two-point gap is measured reliably.', params: { n: 14079, pa: 0.8, pb: 0.82, rho: 0 } },
    paired: { label: 'Paired comparison', caption: 'When two models get mostly the same questions right, comparing them question by question cancels much of the noise [@miller2024-errorbars].', params: { n: 1000, pa: 0.8, pb: 0.82, rho: 0.6 } },
  },
};

// ---------------------------------------------------------------- roofline
const rooflineGpu = {
  label: 'H100 SXM',
  bandwidthTBs: { value: 3.35, cite: 'nvidia-h100-page' },
  formats: {
    bf16: { label: 'BF16, dense', bytes: 2, peakTflops: { value: 989, cite: 'shah2024-fa3' } },
    fp8: { label: 'FP8, dense', bytes: 1, peakTflops: { value: 1979, cite: 'derived' } }, // half the page's 3,958 with sparsity
    fp32: { label: 'FP32, no tensor cores', bytes: 4, peakTflops: { value: 67, cite: 'nvidia-h100-page' } },
  },
};
const rooflineExplorer: ExplorerDef<any> = {
  title: 'The roofline: arithmetic or memory?',
  chapter: 'gpu',
  summary: 'Pick an operation and its size. The roofline shows whether the GPU will be waiting on arithmetic or on memory, and a lower bound on how long the operation takes.',
  leavesOut:
    'Both roofs are peak figures that real code does not reach: well-tuned large matrix multiplies get perhaps three quarters of peak, and memory rarely streams at full bandwidth. Memory traffic here assumes each matrix is read or written exactly once, which good kernels approach by reusing tiles from on-chip memory. Caches, kernel launch time and clock speed changes under load are ignored.',
  presets: {
    default: { label: 'A training matmul', caption: 'A large matrix multiply, as in training with thousands of tokens at once, does hundreds of operations per byte and is limited by arithmetic.', params: { gpu: rooflineGpu, op: 'matmul', M: 8192, N: 4096, K: 4096, fmt: 'bf16' } },
    decode: { label: 'Generating for one user', caption: 'Generating one token multiplies a single row by each weight matrix. About one operation per byte: the GPU spends nearly all its time waiting for memory.', params: { gpu: rooflineGpu, op: 'matmul', M: 1, N: 4096, K: 4096, fmt: 'bf16' } },
    batch: { label: 'Sixty-four users', caption: 'Batching many users shares each read of the weights, raising the intensity in proportion, but it is still below the ridge.', params: { gpu: rooflineGpu, op: 'matmul', M: 64, N: 4096, K: 4096, fmt: 'bf16' } },
    elementwise: { label: 'Adding two arrays', caption: 'Elementwise operations, such as adding a residual, do one operation per element and can never use the arithmetic units fully.', params: { gpu: rooflineGpu, op: 'elementwise', M: 4096, N: 4096, K: 1, fmt: 'bf16' } },
    fp8: { label: 'The same in FP8', caption: 'Halving the bytes per number doubles the intensity. But FP8 also doubles the peak, so the ridge point moves right by the same factor, and the operation sits in the same place relative to it.', params: { gpu: rooflineGpu, op: 'matmul', M: 8192, N: 4096, K: 4096, fmt: 'fp8' } },
  },
};

// ---------------------------------------------------------------- power budget
const powerBase = {
  serverKW: { value: 10.2, cite: 'nvidia-dgx-h100' },
  load: 0.8, perRack: 4, pue: 1.09,
  pueRefs: [
    { label: 'Google fleet average', value: 1.09, cite: 'google-pue' },
    { label: 'Uptime Institute survey average, as reported by Google', value: 1.54, cite: 'google-pue' },
  ],
  price: { value: 9.52, cite: 'eia-epm-5-6a' },
};
const powerBudget: ExplorerDef<any> = {
  title: 'The power bill for a cluster',
  chapter: 'datacentre',
  summary: 'Choose a number of GPUs, how hard they run and how efficient the building is. See the power the cluster draws, the racks it fills and what a year of electricity costs.',
  leavesOut:
    'Servers are eight-GPU DGX H100 systems at their documented maximum draw, scaled down by an assumed average load [@assume]; real draw varies by workload. Network switches, storage and CPUs outside the servers are counted only through PUE. The electricity price is a national average for industrial customers [@eia-epm-5-6a]; large data centres negotiate their own rates, which vary widely by place and contract.',
  presets: {
    default: { label: 'One server', caption: 'A single eight-GPU server can draw up to 10.2 kW [@nvidia-dgx-h100].', params: { ...powerBase, gpus: 8 } },
    pod: { label: 'A pod of three thousand GPUs', caption: 'The size of one pod in the network Meta built for Llama 3 [@llama3-2024].', params: { ...powerBase, gpus: 3072 } },
    llama: { label: 'Sixteen thousand GPUs', caption: 'Llama 3 405B trained on up to sixteen thousand H100s [@llama3-2024]. At this scale the whole facility draws well over ten megawatts [@derived].', params: { ...powerBase, gpus: 16384 } },
    inefficient: { label: 'A less efficient building', caption: 'The same sixteen thousand GPUs in a facility with the survey-average PUE. The overhead grows about sixfold, from roughly one and a half megawatts to nine [@derived].', params: { ...powerBase, gpus: 16384, pue: 1.54 } },
  },
};


// ---------------------------------------------------------------- parallelism planner
const parallelBase = {
  model: { label: 'Llama 3 405B', params: { value: 405e9, cite: 'llama3-2024' } },
  seqs: { value: 2048, cite: 'derived' },           // 16M tokens per batch at 8,192 tokens per sequence (Table 4)
  seqLen: { value: 8192, cite: 'llama3-2024' },
  bytesPerElement: 2,
  link: { value: 50, cite: 'derived' },              // 400 Gb/s per GPU
  tflops: { value: 430, cite: 'llama3-2024' },
  hbm: { value: 80, cite: 'llama3-2024' },
};
const parallel: ExplorerDef<any> = {
  title: 'Splitting a model across GPUs',
  chapter: 'distributed-training',
  summary: 'Choose how many GPUs, how to split each layer, how to split the stack of layers, and how much to shard. See whether the model fits, how long the pipeline sits idle, and how much data each GPU must send every step.',
  leavesOut:
    'Memory counts only weights, gradients and optimizer state at 16 bytes per parameter [@rajbhandari2020-zero]; activations, which the training chapter covers, are left out and add many gigabytes. Each micro-batch is assumed to be one sequence [@assume]. Network traffic counts only the data-parallel exchange of gradients and weights, in 2-byte numbers [@assume]; Llama 3 reduced gradients in 32-bit numbers, which doubles it [@llama3-2024]. Tensor and pipeline traffic, the overlap of communication with computation, and context parallelism are not modelled. Compute time assumes every GPU sustains the throughput Llama 3 reported on 8,192 GPUs [@llama3-2024].',
  presets: {
    default: { label: 'Llama 3 on eight thousand GPUs', caption: 'The layout in the first row of Llama 3\'s Table 4: tensor parallel within each server, sixteen pipeline stages, sixty-four data-parallel copies [@llama3-2024]. The paper does not report how many stages each GPU runs, so the interleaving shown is an assumption [@assume].', params: { ...parallelBase, gpus: 8192, tp: 8, pp: 16, v: 4, shard: 'os+g' } },
    replicate: { label: 'Copy the model everywhere', caption: 'Plain data parallelism gives every GPU the whole model. At sixteen bytes per parameter that is thousands of gigabytes per GPU: it cannot run [@derived].', params: { ...parallelBase, gpus: 2048, tp: 1, pp: 1, v: 1, shard: 'none' } },
    zero: { label: 'Shard everything', caption: 'Full sharding divides the model states across all copies, so they fit easily. But every step each GPU must send and receive about three times the model\'s size, which over the network takes about as long as the computation [@derived].', params: { ...parallelBase, gpus: 2048, tp: 1, pp: 1, v: 1, shard: 'full' } },
    bubble: { label: 'A pipeline without interleaving', caption: 'The Llama layout with one stage per GPU. With thirty-two micro-batches flowing through sixteen stages, the idle bubble is nearly half the useful time [@derived].', params: { ...parallelBase, gpus: 8192, tp: 8, pp: 16, v: 1, shard: 'os+g' } },
    wide: { label: 'Tensor parallel across servers', caption: 'A tensor-parallel group of sixteen spans two servers. Its frequent exchanges now cross the network, which is about eighteen times slower than NVLink [@derived].', params: { ...parallelBase, gpus: 8192, tp: 16, pp: 8, v: 4, shard: 'os+g' } },
  },
};

// ---------------------------------------------------------------- serving
const serveBase = {
  models: llamaModels,
  gpu: { label: 'H100', memGB: { value: 80, cite: 'llama3-2024' }, bwTBs: { value: 3.35, cite: 'nvidia-h100-page' }, peakTflops: { value: 989, cite: 'shah2024-fa3' } },
  model: 'llama3-8b', gpus: 1, weightBytes: 2, kvBytes: 2, context: 4096, batch: 1,
};
const serving: ExplorerDef<any> = {
  title: 'Serving many users at once',
  chapter: 'inference',
  summary: 'Choose a model, how many GPUs, how many users share them, how long their conversations are, and how many bytes each number takes. See what fits in memory and how fast each user gets tokens.',
  leavesOut:
    'Times are lower bounds: every byte of weights and KV cache is read once per step at the full memory bandwidth, and arithmetic runs at the dense BF16 peak [@shah2024-fa3]. Real servers reach a fraction of both. Every conversation is assumed to be at the full context length, while real ones vary. Memory for activations and workspace, the cost of the prefill stage, and the communication between GPUs are left out. Weights split evenly across GPUs.',
  presets: {
    default: { label: 'One user', caption: 'One user on one GPU. Every new token needs all sixteen gigabytes of weights read from memory, so the GPU spends its time waiting on memory, not arithmetic [@derived].', params: { ...serveBase } },
    batch: { label: 'Sixty-four users', caption: 'Sixty-four users share each read of the weights. Total throughput rises about twentyfold, while each user gets tokens about three times more slowly [@derived].', params: { ...serveBase, batch: 64 } },
    full: { label: 'Too many users', caption: 'With a hundred and twenty-eight conversations the KV cache no longer fits beside the weights. Memory, not arithmetic, caps the batch [@derived].', params: { ...serveBase, batch: 128 } },
    long: { label: 'One very long conversation', caption: 'A single conversation at the longest context Llama 3 supports needs a KV cache larger than the model itself [@derived].', params: { ...serveBase, context: 131072 } },
    big: { label: 'Llama 3 405B in BF16', caption: 'In 16-bit numbers the largest Llama 3 model does not fit in one server of eight GPUs; Meta served it across two [@llama3-2024].', params: { ...serveBase, model: 'llama3-405b', gpus: 8 } },
    fp8: { label: 'Llama 3 405B in FP8', caption: 'With weights in one-byte numbers the same model fits on one server with room for a batch of conversations. Meta reported FP8 had very limited impact on responses [@llama3-2024].', params: { ...serveBase, model: 'llama3-405b', gpus: 8, weightBytes: 1, batch: 16 } },
  },
};

// ---------------------------------------------------------------- speculative decoding
const L23 = 'leviathan2023-speculative';
const speculative: ExplorerDef<any> = {
  title: 'Guess ahead, check in one go',
  chapter: 'inference',
  summary: 'A small draft model guesses several tokens and the large model checks them all at once. Set how often the guesses are accepted, how many to draft, and how fast the draft is. See the expected speed-up and the extra arithmetic it costs.',
  leavesOut:
    'The formulas assume each guess is accepted independently with the same probability, which the paper notes is only an approximation [@leviathan2023-speculative]. They also assume the large model checks several tokens in the time it takes to produce one, which holds when decoding is limited by memory, not arithmetic. The draft\'s arithmetic per token is taken to be its share of the run time [@assume].',
  presets: {
    default: { label: 'A good small draft', caption: 'Close to one of the paper\'s settings: T5-small drafting for an 11 billion parameter T5 on translation, where it measured a 3.4 times speed-up [@leviathan2023-speculative].', params: { alpha: 0.75, gamma: 7, c: 0.02, ref: { label: 'Measured in the paper', value: 3.4, cite: L23 } } },
    poor: { label: 'A poor draft', caption: 'When only half the guesses are accepted, long drafts are mostly wasted. The speed-up falls and the arithmetic thrown away rises [@derived].', params: { alpha: 0.5, gamma: 7, c: 0.02, ref: null } },
    slow: { label: 'A larger, slower draft', caption: 'T5-large as the draft is accepted more often, but each guess costs more [@leviathan2023-speculative]. The paper measured only 1.7 times [@leviathan2023-speculative], below the formula\'s prediction.', params: { alpha: 0.82, gamma: 7, c: 0.11, ref: { label: 'Measured in the paper', value: 1.7, cite: L23 } } },
  },
};

// ---------------------------------------------------------------- cost and energy per token
const costBase = {
  ...serveBase,
  batch: 64,
  price: { value: 2, cite: 'deepseek-v3-2024' },
  busy: 0.5,
  serverKW: { value: 10.2, cite: 'nvidia-dgx-h100' },
  load: 0.8,
  pue: { value: 1.09, cite: 'google-pue' },
  tokensPerAnswer: 500,
  measured: { label: 'Google, median Gemini Apps text prompt, measured', value: 0.24, cite: 'elsworth2025-google' },
};
const tokenCostDef = (mode: 'cost' | 'energy'): ExplorerDef<any> => ({
  title: mode === 'cost' ? 'What a token costs' : 'The energy in an answer',
  chapter: mode === 'cost' ? 'economics' : 'energy',
  summary: mode === 'cost'
    ? 'Rent GPUs by the hour, serve a model on them, and see what each million generated tokens costs. Batching and keeping the GPUs busy matter more than almost anything else.'
    : 'Follow the power of a serving GPU into the tokens it generates. See the energy of one token and of a whole answer, and compare it with a measured figure.',
  leavesOut:
    'Speeds are the lower bounds from the serving explorer, so real costs and energy per token are higher. The rental price is the figure DeepSeek assumed per H800 GPU-hour for its own cost estimate, used here for an H100; it is not a market quote [@deepseek-v3-2024]. Each GPU is charged an eighth of a DGX H100 at its maximum draw [@nvidia-dgx-h100], scaled by an assumed average load [@assume]. Idle time costs money but its energy is not counted. Prefill, the prompt, is ignored, and the answer length is an assumption [@assume]. Staff, software and the cost of training are left out.',
  presets: mode === 'cost' ? {
    default: { label: 'A small model, well batched', caption: 'Llama 3 8B serving sixty-four conversations on one GPU, busy half the time, costs well under a dollar per million tokens at this price [@derived].', params: { ...costBase, mode } },
    alone: { label: 'One user at a time', caption: 'The same GPU serving one conversation at a time. The hourly price is the same, but each token costs about twenty times more [@derived].', params: { ...costBase, mode, batch: 1 } },
    big: { label: 'A large model', caption: 'Llama 3 405B in FP8 on a server of eight GPUs, with sixteen conversations at once. Bigger models cost more per token because every token reads more weights [@derived].', params: { ...costBase, mode, model: 'llama3-405b', gpus: 8, weightBytes: 1, batch: 16 } },
  } : {
    default: { label: 'A small model, well batched', caption: 'Llama 3 8B with sixty-four conversations on one GPU. An answer of five hundred tokens takes a few hundredths of a watt-hour by this estimate [@derived].', params: { ...costBase, mode } },
    alone: { label: 'One user at a time', caption: 'With one conversation per GPU, the same power is spread over far fewer tokens, and the energy per answer rises about twentyfold [@derived].', params: { ...costBase, mode, batch: 1 } },
    big: { label: 'A large model', caption: 'Llama 3 405B in FP8 on eight GPUs. Answers cost more than a watt-hour by this estimate, several times Google\'s measured median prompt [@derived].', params: { ...costBase, mode, model: 'llama3-405b', gpus: 8, weightBytes: 1, batch: 16 } },
  },
});
const tokencost = tokenCostDef('cost');
const answerenergy = tokenCostDef('energy');

// ---------------------------------------------------------------- superposition
const superpositionDef: ExplorerDef<any> = {
  title: 'More features than dimensions',
  chapter: 'safety-governance',
  summary: 'Store many features as directions in a space with fewer dimensions, then read each one back with a dot product. See how much they interfere, and how sparsity makes it work.',
  leavesOut:
    'Feature directions here are random. A trained model arranges them to interfere less, and filters the read-out with nonlinearities instead of one fixed threshold [@elhage2022-superposition]. Every feature is given the same strength and the same chance of being active. The interference is treated as the sum of independent overlaps, a good approximation when many features are active [@derived].',
  presets: {
    default: { label: 'As many features as dimensions', caption: 'Sixty-four random directions in sixty-four dimensions are not quite at right angles, so reading one feature picks up a little of the others [@derived].', params: { dims: 64, features: 64, active: 3, threshold: 0.5 } },
    sparse: { label: 'A thousand sparse features', caption: 'Sixteen times more features in the same space. Each read is just as clean, because only a few features are ever active at once, but with so many absent features, about two per input read as present by mistake [@derived].', params: { dims: 64, features: 1000, active: 3, threshold: 0.5 } },
    dense: { label: 'A thousand busy features', caption: 'The same thousand features, but fifty active at once. The interference swamps the signal and nothing can be read reliably [@derived].', params: { dims: 64, features: 1000, active: 50, threshold: 0.5 } },
    wide: { label: 'A million features in a wide space', caption: 'In 4,096 dimensions, the width of Llama 3 8B [@llama3-2024], a million random directions with thirty active at once can still be read with almost no mistakes [@derived].', params: { dims: 4096, features: 1000000, active: 30, threshold: 0.5 } },
  },
};

export const explorers: Record<string, ExplorerDef<any>> = {
  'tiny-network': tinyNetwork,
  descent: descentExplorer,
  backprop,
  memory,
  tokenizer,
  attention,
  sampling,
  scaling,
  preference,
  evalnoise,
  roofline: rooflineExplorer,
  power: powerBudget,
  parallel,
  serving,
  speculative,
  tokencost,
  answerenergy,
  superposition: superpositionDef,
  'number-format': numberFormat,
  'magnitude-ladder': ladder,
  'token-journey': journey,
};
