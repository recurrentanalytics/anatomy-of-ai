---
id: memory-bound
title: "Why chatbots wait on memory, not arithmetic"
summary: The single idea that explains most of how models are served. Generating a token is limited by how fast weights can be read, not by how fast they can be multiplied, and almost every serving trick follows from that.
asOf: 2026-12
order: 1
chapters: [gpu, inference, foundations]
---

Ask what limits how fast a chatbot answers, and the natural guess is computing power. GPUs are sold on their arithmetic speed, and that speed has grown enormously. The surprising answer is that, for generating text, arithmetic is rarely the limit. Memory is. This page builds that idea slowly, from one multiplication up to a whole serving system, because it explains so much of the rest.

## Two speeds

A GPU has two speeds that matter here.

- **How fast it can do arithmetic.** An H100's dense BF16 peak is 989 TFLOP/s [@shah2024-fa3]: almost a thousand trillion operations a second.
- **How fast it can read its main memory.** NVIDIA's specification gives the H100 SXM up to 3.35 TB/s of memory bandwidth [@nvidia-h100-page].

Both are huge, and neither number alone says much. What matters is their ratio.

::: box calc The ratio that decides everything
Divide one by the other:

$$
\frac{989 \times 10^{12} \text{ FLOP/s}}{3.35 \times 10^{12} \text{ bytes/s}} \approx 295 \text{ FLOPs per byte}
% [@derived]
$$

To keep its arithmetic units busy, the GPU must do about 295 operations for every byte it reads from memory [@derived]. A calculation that does fewer operations per byte will leave the arithmetic idle, waiting for data. This ratio is the ridge point of the roofline in the GPU chapter.
:::

The number of operations a calculation does per byte it reads is its [[arithmetic-intensity|arithmetic intensity]]. Everything below is about whether a calculation's intensity is above or below about 295 [@derived].

## One multiplication

Generating text is mostly multiplying vectors by weight matrices. Take a weight matrix with $n$ rows and $n$ columns, stored in BF16 at 2 bytes per number [@wang2019-bf16], and multiply it by a single vector.

::: box calc The intensity of one token
Each weight is read once and used once: one multiplication and one addition, 2 FLOPs [@derived]. Reading it costs 2 bytes [@derived]. So the intensity is about

$$
\frac{2 \text{ FLOPs}}{2 \text{ bytes}} = 1 \text{ FLOP per byte}
% [@derived]
$$

That is about 295 times below what the H100 needs to stay busy [@derived]. While generating a single token for a single user, the GPU spends nearly all its time waiting for weights to arrive.
:::

{{explorer roofline preset="decode"}}

Compare training, or the prefill stage that reads a prompt. There, thousands of tokens pass through the same weight matrix at once. Each weight is read once and used thousands of times, so the intensity is in the thousands, well above the ridge [@derived]. Training is limited by arithmetic. Generating is limited by memory. The same chip, the same weights, opposite bottlenecks.

## Why a token takes as long as it does

If generation is limited by reading, the time per token is roughly the time to read everything the model needs once.

::: box calc A lower bound on speed
Llama 3 8B has about 8 billion parameters [@llama3-2024], about 16 GB in BF16 [@derived]. Reading 16 GB at the specification's peak bandwidth of 3.35 TB/s [@nvidia-h100-page] takes at least

$$
\frac{16 \times 10^9}{3.35 \times 10^{12}} \approx 4.8 \text{ ms}
% [@derived]
$$

so at most about 200 tokens per second for one user [@derived], however fast the arithmetic. The arithmetic itself, about $1.6 \times 10^{10}$ FLOPs per token [@derived], would take about 0.016 ms at peak [@derived].
:::

::: box confusion A faster chip may not make chat faster
If a new GPU doubles its arithmetic peak but keeps the same memory bandwidth, single-user generation barely speeds up: it was never waiting on arithmetic. What speeds it up is more bandwidth, or fewer bytes to read.

This is why memory bandwidth figures matter so much for inference hardware, and why the arithmetic peak on a datasheet is a poor guide to how fast a chatbot will answer. It is also why the next tricks all work by reducing bytes or sharing them.
:::

## Every serving trick, from one idea

Once generation is seen as a memory problem, the techniques in the inference chapter stop looking like a list and start looking like consequences.

**Batching shares the reading.** Serve 64 users at once [@assume] and each weight, read once, is used 64 times. The intensity rises from about 1 to about 64 FLOPs per byte [@derived]. To reach the H100's ridge of about 295, a batch of roughly 300 would be needed [@derived], if the weights were the only bytes read.

**But the KV cache must be read too.** Each user's conversation has its own cache, read in full at every step, and it is not shared. For Llama 3 8B a 4,096-token conversation's cache is about 0.54 GB [@derived]. With 64 such conversations the cache totals about 34 GB, more than twice the weights [@derived]. Batching shares the weights but not the cache, so long conversations erode its benefit.

**Quantisation reads fewer bytes.** Storing weights in FP8 halves the bytes per weight, and for a memory-bound step it roughly halves the time. Meta reported up to 50% higher throughput for Llama 3 405B in the prefill stage with FP8 [@llama3-2024], and a substantially better trade-off between throughput and latency in decoding [@llama3-2024].

**Grouped-query attention shrinks the cache.** Llama 3 8B shares each key and value head among four query heads [@llama3-2024], so its cache is a quarter of the size it would otherwise be [@derived].

**Speculative decoding uses the idle arithmetic.** Since the arithmetic units are mostly waiting, the large model can check several drafted tokens in one pass at roughly the cost of producing one [@leviathan2023-speculative].

{{explorer serving preset="batch"}}

::: box confusion FP8 does not move a calculation across the ridge
Halving the bytes per number doubles a calculation's intensity. It is tempting to conclude that FP8 pushes memory-bound work towards being compute-bound. But the H100's FP8 arithmetic peak is also double its BF16 peak, so the ridge point doubles too [@derived]. The calculation stays in the same place relative to the ridge. FP8 still helps a memory-bound step, because it halves the bytes that must be read; it just does not change which resource is the limit.
:::

## Where the idea stops

Three cautions keep the idea honest.

1. **These are lower bounds.** Real kernels do not stream memory at the full rated bandwidth, and there are other costs: launching kernels, moving data between GPUs, scheduling.
2. **Prefill is different.** Reading a long prompt processes thousands of tokens at once and is limited by arithmetic. A request with a long prompt and a short answer behaves more like training than like chat.
3. **Long contexts change the balance.** As conversations grow, the cache, not the weights, dominates what must be read, and attention itself becomes a large share of the work. The next deep dive is about that.

::: box connects Where this connects
- The [GPU](#/chapters/gpu) chapter introduces the roofline and arithmetic intensity.
- The [inference](#/chapters/inference) chapter covers batching, quantisation and speculative decoding.
- The [attention deep dive](#/deep/attention-quadratic) follows the cost of long contexts.
:::
