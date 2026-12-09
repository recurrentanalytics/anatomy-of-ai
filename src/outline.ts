// The planned shape of the atlas. Pages that exist in content/ are linked; the rest are shown as planned.
export type OutlineEntry = { id: string; title: string; blurb: string };
export type OutlinePart = { id: string; title: string; blurb: string; chapters: OutlineEntry[] };

export const parts: OutlinePart[] = [
  {
    id: 'start',
    title: 'Start here',
    blurb: 'The tools and the map: the maths everything rests on, then one token followed all the way through.',
    chapters: [
      { id: 'foundations', title: 'Foundations', blurb: 'Vectors, matrices, probability, derivatives, number formats and a feel for scale.' },
      { id: 'follow-a-token', title: 'Follow a token', blurb: 'One prompt from keypress to answer, through every layer of software and hardware.' },
    ],
  },
  {
    id: 'model',
    title: 'Part I. The model',
    blurb: 'What a language model is, how it learns, and how we know whether it learned anything.',
    chapters: [
      { id: 'neural-networks', title: 'Neural networks without hand-waving', blurb: 'Neurons as arithmetic, layers as matrix products, and what "learning a function" means.' },
      { id: 'training', title: 'Training', blurb: 'Loss, gradient descent, backpropagation and the optimisers that make it work at scale.' },
      { id: 'data-and-tokens', title: 'Data and tokenisation', blurb: 'Where training text comes from, how it is cleaned, and how it becomes numbers.' },
      { id: 'transformer', title: 'Attention and the transformer', blurb: 'The architecture behind every large language model, one matrix at a time.' },
      { id: 'scaling-laws', title: 'Scaling laws', blurb: 'Why bigger models trained on more data get predictably better, and where that stops.' },
      { id: 'post-training', title: 'Post-training', blurb: 'Fine-tuning, RLHF, reinforcement learning and reasoning models.' },
      { id: 'evaluation', title: 'Evaluation and benchmarks', blurb: 'How models are measured, and the many ways the measurements mislead.' },
    ],
  },
  {
    id: 'machine',
    title: 'Part II. The machine',
    blurb: 'The hardware and systems that make training and serving possible.',
    chapters: [
      { id: 'gpu', title: 'GPU anatomy', blurb: 'Cores, tensor cores, the memory hierarchy, HBM and the roofline.' },
      { id: 'datacentre', title: 'Interconnect and the datacentre', blurb: 'NVLink, InfiniBand, racks, power delivery and cooling.' },
      { id: 'distributed-training', title: 'Distributed training', blurb: 'Data, tensor, pipeline and expert parallelism, and what each costs.' },
      { id: 'inference', title: 'Inference and serving', blurb: 'The KV cache, batching, quantisation and speculative decoding.' },
    ],
  },
  {
    id: 'world',
    title: 'Part III. The world',
    blurb: 'Money, energy, supply chains and the question of control.',
    chapters: [
      { id: 'economics', title: 'Economics and supply chain', blurb: 'Fabs, packaging, prices and the cost of a token.' },
      { id: 'energy', title: 'Energy and the grid', blurb: 'From chip to rack to site to grid, and what the numbers do and do not show.' },
      { id: 'safety-governance', title: 'Interpretability, safety and governance', blurb: 'Looking inside models, making them behave, and who decides.' },
    ],
  },
];
