# Anatomy of AI: proposal (before any building)

Status: draft for your review. Nothing is built yet. Decisions I need from you are at the end.

## 1. Shape of the atlas

Three parts after two opening chapters. The order follows dependencies: you need training before
attention makes sense ("the weights are learned" has to mean something), and you need the GPU
before inference serving makes sense.

| # | Chapter | Main explorer (presets embedded in the text) |
|---|---------|----------------------------------------------|
| 0 | Foundations: vectors, matrices, matmul, probability, softmax, derivatives, chain rule, number formats, orders of magnitude | **Number-format lab**: type a number, see its bits in FP32 / BF16 / FP16 / FP8 (E4M3, E5M2) / INT8 / INT4, the rounding error and the representable range. **Magnitude ladder**: FLOPs, bytes, watts, tokens, dollars on one log scale |
| 1 | Follow a token: keypress to answer and back | **Journey stepper**: one prompt, stage by stage (tokenizer, embedding, layers, sampling, network, datacentre, GPU, power), each stage with what happens, rough time and energy, and a link to the chapter that explains it |
| **Part I** | **The model** | |
| 2 | Neural networks without hand-waving | **Tiny network playground**: a small MLP trained live in the browser on 2D data; see every neuron, weight and the decision boundary |
| 3 | Training: loss, gradient descent, backprop, optimisers | **Descent explorer**: a 2D loss surface with SGD / momentum / Adam and a learning-rate slider; **backprop stepper** on a small computation graph, forward then backward, one node at a time |
| 4 | Data and tokenisation | **Tokenizer playground**: BPE trained live on a small corpus, merge by merge; compare token counts across languages and code |
| 5 | Attention and the transformer | **Attention visualiser** on a tiny transformer we train ourselves on a toy task (so every weight is real and inspectable); **sampling explorer** (logits, temperature, top-k, top-p) |
| 6 | Scaling laws | **Scaling-law explorer**: published fitted laws, a compute budget, the compute-optimal model size and token count, Kaplan versus Chinchilla side by side |
| 7 | Post-training: fine-tuning, RLHF, RL, reasoning models | **Toy RL explorer**: a policy over a handful of answers, a reward model, a KL penalty slider; watch reward hacking appear when the reward model is wrong |
| 8 | Evaluation and benchmarks | **Benchmark noise explorer**: questions, accuracy, confidence intervals, "is model A really better than B", the effect of contamination |
| **Part II** | **The machine** | |
| 9 | GPU anatomy: cores, tensor cores, memory hierarchy, HBM, roofline | **Roofline explorer** with dated datasheet presets (peak versus achievable marked) and kernel presets (big matmul, decode step, elementwise op) |
| 10 | Interconnect and the datacentre: NVLink, InfiniBand, power, cooling | **Collective timer**: all-reduce time against message size and link bandwidth; **rack budget**: power and heat per rack |
| 11 | Distributed training: data, tensor, pipeline, expert parallelism | **Parallelism planner**: choose degrees, see memory per GPU, communication volume and pipeline bubble |
| 12 | Inference and serving: KV cache, batching, quantisation, speculative decoding | **Memory calculator** (training and inference: weights, gradients, optimiser state, activations, KV cache; also embedded in ch. 3 and 11); **decode throughput** against batch size |
| **Part III** | **The world** | |
| 13 | Economics and supply chain: fabs, packaging, cost per token | **Cost calculator**: training cost and cost per token from GPU-hours, utilisation and price, all inputs dated and editable |
| 14 | Energy and the grid | **Power budget**: from chip to rack to site to grid, with PUE and the gap between nameplate and real load |
| 15 | Interpretability, safety and governance | **Ablation explorer** on the same tiny transformer from ch. 5: switch heads off, see what breaks |

Plus:
- **The whole story** (one-pass overview page, read first and last).
- **Case studies**, each a timeline with a hand calculation and "wrong lessons". Candidates to verify
  against primary sources before I commit to any of them:
  1. A published large training run with its hardware failure log (e.g. the Llama 3 technical report, or Meta's OPT logbook).
  2. The compute-optimal correction (Kaplan et al. 2020 versus Hoffmann et al. 2022).
  3. The DeepSeek-V3 training-cost figure and the debate about what it does and does not include.
  4. US export controls on AI chips (BIS rules, primary documents in the Federal Register).
  5. A datacentre grid story with a regulator record (e.g. a FERC order on co-located load at a nuclear plant).
  6. An evaluation controversy with a paper behind it (e.g. GSM1k on contamination, or the "Leaderboard Illusion" study of chatbot arenas).
- **Hard ideas, slowly**: attention; backpropagation; why scaling laws hold and where they break;
  memory-bound versus compute-bound; the KV cache; mixed precision; why RL on language models works.
- **A geography of compute**: an offline map (bundled public-domain world outlines, no tile server)
  with fabs, datacentre regions and power data, each layer with its source and a caveat box
  ("a cloud region is not a building", "announced is not built").
- **Glossary** and **concept map** (a graph built from the glossary cross-links, not drawn by hand).
- **Sources** page with status badges and "as of" dates.

## 2. Content pipeline

```
content/
  chapters/00-foundations.md ...   Markdown + YAML front matter
  cases/*.md   deep-dives/*.md   story.md   map.md
  glossary.yaml                    term, short definition, see-also, sources
  sources.yaml                     key, title, authors, year, url, kind, status, note, accessed
  map/*.yaml                       sited data points, each with a source key
src/explorers/*                    each explorer exports its presets (name, params, caption)
scripts/build-content.ts           compiles content to JSON the app loads; fails on any lint error
```

Markdown extensions:
- `[@key]`, `[@derived]`, `[@assume]` citations; `[[term|text]]` glossary links.
- Depth blocks: `:::engineer` and `:::code` (hidden at the "main" depth, shown at "+ Engineer" / "+ In code").
- Boxes: `:::box{kind=why|steps|confusion|engineer|code|history|connects|calc}`.
- Explorer embeds: `{{explorer roofline preset="h100-decode"}}`.
- Inline dates: `{as of 2026-12}`.

Build-time lint (the build fails on any of these):
- Any sentence with a digit (prose, headings, captions, list items, table cells, front matter,
  preset captions) without `[@...]` in the same sentence. Code blocks, inline code and math
  blocks are exempt; product names with digits (FP32, H100, ...) are on a short, reviewed allowlist.
- Unknown citation key, unknown glossary term, unknown explorer or preset.
- Sentences with "today", "now", "currently", "latest" and similar, without an `{as of ...}` tag.
- Every chapter has at least one `calc` box and one `confusion` box.
- Sources with `kind: marketing` cannot be cited without a qualifier tag (`peak`, `sparse`, `vendor`).
- Em and en dashes anywhere in content.
- Sources of status `to-check` are allowed but counted, and the sources page lists them openly.

Source status rules I will follow: **checked** only when I fetched and read the passage myself, with
the section or page in the note; **excerpt** when I saw it only in search snippets; **corroborated**
only with two independent sources named in the note; otherwise **to-check**. If I cannot reach a
source I say so and leave it unchecked.

## 3. Tech

- Vite + TypeScript, hash router, Preact for explorers (small, typed), SVG/canvas drawn by hand.
- Math rendered with KaTeX and code with Shiki **at build time**, so pages work offline with no runtime fetches.
- PWA: web manifest + service worker precaching every route and the content JSON.
- Checks: Playwright crawls every route, fails on console errors, runs axe on each, saves screenshots.
- Deploy: GitHub Actions to GitHub Pages; the content lint runs in CI too.

## 4. Phases

1. Scaffold, content pipeline, lint, route shell, design system, PWA, CI and deploy.
2. Chapter 0 and chapter 1 end to end (text at three depths, explorers, glossary, sources).
3. Chapters 2 to 15, in part order.
4. Case studies, deep dives, the map, the whole story, concept map.

After each phase: build, browser check of every route (console + axe), screenshots, commit, deploy,
and a short report of what changed and what is still unverified.
