---
id: story
title: The whole story
summary: The entire atlas in one pass, from a single number to the rules that govern whole industries. Read it first for the shape, and again at the end to see how the parts fit.
---

This page tells the whole subject as one story. Each section is a summary of a chapter, and each links to it. Nothing here is new: every number comes from a chapter, with the same source. If a step feels too quick, follow the link.

## Part I: what a model is

### Numbers all the way down

A computer stores everything as numbers of fixed size. The format matters more than you would expect. [[bf16|BF16]] keeps the same eight exponent bits as FP32, so it covers the same range, but keeps only seven mantissa bits [@kalamkar2019]. That trade of precision for range is why large models can train in half the memory. A model with about 8 billion weights needs about 32 GB in FP32 and 16 GB in BF16 [@derived]. Read [Foundations](#/chapters/foundations).

### One token's journey

A language model does one thing, over and over. It reads a sequence of [[token|tokens]] and produces a score for every possible next token. Llama 3 has a vocabulary of 128,000 tokens, so each step produces 128,000 scores [@llama3-2024]. A softmax turns the scores into probabilities, one token is picked, it is appended, and the loop runs again. Everything else in this atlas is about how that step is built, trained, run and paid for. Read [Follow a token](#/chapters/follow-a-token).

### Learning from mistakes

A neural network is a long chain of multiplications and simple bends. Training nudges every weight a little in the direction that would have made the last prediction less wrong. Backpropagation computes that direction for all weights at once, and an optimiser such as Adam decides how far to move [@kingma2015-adam]. Read [Neural networks](#/chapters/neural-networks) and [Training](#/chapters/training).

### What the model eats

Text is cut into tokens by a method learned from data, usually a variant of byte-pair encoding [@sennrich2016-bpe]. The amounts are huge. Llama 3 405B was trained on 15.6 trillion tokens [@llama3-2024]. Read [Data and tokens](#/chapters/data-and-tokens).

### The transformer

The [[transformer]], introduced in 2017 [@vaswani2017], gives each token a way to look at the tokens before it. That mechanism is [[attention]]. Each token asks a question, every earlier token offers a key, and the answer is a weighted mix of their values. Stack a few dozen such layers, each followed by a small network applied to every token, and you have the model. Llama 3 8B has 32 layers, vectors of 4,096 numbers, and a vocabulary of 128,000 tokens [@llama3-2024]. Read [The transformer](#/chapters/transformer) and the hard idea [Why attention is quadratic](#/deep/attention-quadratic).

## Part II: making it good

### Scale, measured

Loss falls smoothly and predictably as you add parameters, data and compute [@kaplan2020]. The Chinchilla work showed that for a fixed budget the best split is roughly equal growth in both, which comes to about 20 tokens per parameter [@derived]. But compute-optimal for training is not optimal for serving, which is why modern models are trained far past that point. Read [Scaling laws](#/chapters/scaling-laws) and the case [Chinchilla](#/cases/chinchilla).

### From predictor to assistant

A model trained only to predict text is not yet helpful. Post-training changes its behaviour. In the InstructGPT work, the supervised stage used about 13,000 training prompts with responses written by a team of about 40 contractors [@ouyang2022-instructgpt]. Then a reward model, trained on people's rankings, steers further learning [@ouyang2022-instructgpt]. Newer methods such as DPO skip the separate reward model [@rafailov2023-dpo]. Read [Post-training](#/chapters/post-training).

### Knowing what it can do

Benchmarks are samples, and samples have error bars [@miller2024-errorbars]. A score difference smaller than the noise is not a finding. Read [Evaluation](#/chapters/evaluation).

## Part III: the machine

### The chip

A GPU is thousands of small arithmetic units fed by a memory that is fast but never fast enough. By NVIDIA's specification the H100 SXM has 80 GB of [[hbm|high-bandwidth memory]] and can read it at 3.35 terabytes per second [@nvidia-h100-page]. Whether a job is limited by arithmetic or by memory decides almost everything about how fast it runs. Read [The GPU](#/chapters/gpu) and the hard idea [Why decoding is memory-bound](#/deep/memory-bound).

### The building

One GPU is not enough. A large training job used up to 16,384 GPUs at once [@llama3-2024]. They sit in servers, the servers in racks, and the racks behind power, cooling and a network that has to keep them all in step. At that scale something breaks every few hours. Read [The datacentre](#/chapters/datacentre) and the case [Llama 3's interruptions](#/cases/llama3-failures).

### Splitting the work

A model too big for one GPU is cut up. Data parallelism copies it, tensor parallelism splits each layer, pipeline parallelism splits the stack of layers, and sharding spreads the optimiser state [@rajbhandari2020-zero]. Each cut saves memory and costs communication. Llama 3 training sustained 38% to 43% of the H100's peak BF16 rate on its model arithmetic [@llama3-2024]. Read [Distributed training](#/chapters/distributed-training).

### Answering questions

Serving a model is a different problem from training it. Reading a prompt is arithmetic-heavy. Producing each new token is memory-heavy, because all the weights must be read for every step. The key and value cache grows with every token: in BF16 it is 131,072 bytes per token for Llama 3 8B [@derived]. Batching many users together, paging that cache [@kwon2023-vllm] and guessing ahead with a small model [@leviathan2023-speculative] are the main ways to fill the gap. Read [Inference and serving](#/chapters/inference).

## Part IV: the world around it

### Money

DeepSeek reported that the final training run of its V3 model used 2.788 million H800 GPU hours and, at an assumed rental price of 2 dollars per GPU hour, cost 5.576 million dollars [@deepseek-v3-2024]. That figure leaves out research, failed runs and the hardware itself, which is why the case explains what it did and did not buy. Read [Economics and supply chain](#/chapters/economics) and the case [DeepSeek-V3](#/cases/deepseek-v3).

### Energy

Google reported that the median text prompt to its Gemini Apps in May 2025 used 0.24 Wh of energy [@elsworth2025-google]. Whether that is small depends on what you multiply it by, and on where the measurement boundary is drawn. National totals for datacentre energy are harder to pin down, and this atlas says plainly which reports it could not read. Read [Energy and the grid](#/chapters/energy).

### Understanding and control

A model stores more features than it has dimensions, by letting them overlap. This is [[superposition]] [@elhage2022-superposition], and it is why single neurons rarely mean one thing. Sparse autoencoders pull some of those features apart [@templeton2024-monosemanticity]. Meanwhile laws and export rules try to govern the hardware and the models from outside. Read [Interpretability, safety and governance](#/chapters/safety-governance).

## How it fits together

Every part of this story is the same loop seen from a different distance. A token goes in and a score comes out. Training repeats that loop trillions of times to set the weights. The chip, the building and the parallel layout exist to make the loop fast. Serving runs it again for every user. The money and the energy are the bill for running it, and governance is the argument about who should run it and how.

The [map](#/map) shows how the chapters, cases and hard ideas connect, and the [concept map](#/concepts) does the same for the glossary.
