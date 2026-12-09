---
id: attention-quadratic
title: "Why long contexts are expensive: attention and the square of the length"
summary: Every token attends to every earlier token, so the work grows with the square of the sequence. What exactly grows, what does not, and why the famous fix removed the memory cost but not the arithmetic.
asOf: 2026-12
order: 2
chapters: [transformer, inference, gpu]
---

Models that read whole books in one go are expensive to build, and the reason is usually summed up in one phrase: attention is quadratic. That phrase is true, but it hides several different costs that grow at different rates. This page separates them.

## Where the square comes from

In [[attention]], each token compares its query with the key of every token it is allowed to see, and then mixes their values according to those comparisons. With a [[causal-mask|causal mask]], token number $i$ looks at $i$ tokens. Over a sequence of $n$ tokens, the number of comparisons is

$$
1 + 2 + \dots + n = \frac{n(n+1)}{2} \approx \frac{n^2}{2}
% [@derived]
$$

Double the length and the comparisons roughly quadruple [@derived]. That is the square.

::: box calc How fast the square grows
For a sequence of 8,192 tokens, one attention head in one layer computes about $8{,}192^2 / 2 \approx 3.4 \times 10^7$ comparisons [@derived]. At 131,072 tokens, sixteen times longer, it computes about $8.6 \times 10^9$ [@derived], 256 times as many [@derived].

Meta trained Llama 3 on long sequences only in the final stages of pre-training, stating the reason directly: the compute in self-attention layers grows quadratically with sequence length [@llama3-2024].
:::

{{explorer attention preset="mask"}}

## The square versus everything else

Attention is not the only work in a transformer. The weight matrices, in attention's projections and the feed-forward blocks, cost a fixed amount per token whatever the length. So the real question is when the growing term overtakes the fixed one.

Kaplan and colleagues wrote the forward cost per token as about $2N + 2 n_{layer} n_{ctx} d_{model}$: two operations per parameter, plus a term for attention that grows with the context [@kaplan2020]. They noted the attention term is a small fraction as long as the model width $d_{model}$ is larger than $n_{ctx}/12$ [@kaplan2020].

::: box calc When attention catches up with the weights
Set the two terms equal: $2N = 2 n_{layer} n_{ctx} d_{model}$, so $n_{ctx} = N / (n_{layer} d_{model})$ [@derived].

- Llama 3 8B: about 8 billion parameters, 32 layers, width 4,096 [@llama3-2024]. The crossover is about $8 \times 10^9 / (32 \times 4{,}096) \approx 61{,}000$ tokens [@derived].
- Llama 3 405B: 126 layers, width 16,384 [@llama3-2024]. The crossover is about $405 \times 10^9 / (126 \times 16{,}384) \approx 196{,}000$ tokens [@derived].

So for the small model at a context of 128K, attention is already the larger share of the arithmetic [@derived]. Wider models push the crossover further out, which is one reason large models handle long contexts relatively more cheaply per token.
:::

::: box confusion Generating each token is linear, not quadratic
"Attention is quadratic" describes processing a whole sequence. When generating, each new token attends to all $n$ earlier tokens once: that step's attention cost grows linearly with the context, not with its square [@derived]. The square appears only when you add up all the steps of producing or reading a long sequence.

What makes long conversations slow to generate is mostly not arithmetic at all. Each step must read the whole [[kv-cache|KV cache]], which grows linearly with the context, and generation is limited by memory reads [@derived]. For Llama 3 8B, a cache of 131,072 tokens is about 17 GB, more than the model's weights [@derived].
:::

## The memory problem, and its fix

A straightforward implementation computes all the comparison scores for a head, stores them as an $n \times n$ matrix, applies softmax, and then multiplies by the values. The matrix is the problem.

::: box calc The size of the score matrix
For one head and a sequence of 8,192 tokens, the score matrix has $8{,}192^2 \approx 6.7 \times 10^7$ entries [@derived]. In 2-byte numbers that is about 134 MB [@derived]. Llama 3 405B has 128 query heads per layer [@llama3-2024], so storing every head's matrix for one layer would take about 17 GB [@derived].

Writing such matrices to the GPU's main memory and reading them back makes attention limited by memory traffic, not arithmetic. Softmax in particular is an operation that does little work per byte [@dao2022-flashattention].
:::

FlashAttention avoids storing the matrix at all. It splits the queries, keys and values into blocks small enough to fit in the fast on-chip memory, computes attention block by block, and keeps running totals so that softmax comes out exactly right [@dao2022-flashattention]. The full score matrix never reaches main memory. On an A100, the on-chip memory streams at about 19 TB/s against about 1.5 TB/s for main memory [@dao2022-flashattention], so keeping the work on chip makes a large difference.

::: box confusion FlashAttention did not make attention linear
FlashAttention computes exactly the same attention as the standard method [@dao2022-flashattention]. It changes where the intermediate numbers live, not how many comparisons are made. The memory needed for the scores stops growing with the square of the length, but the arithmetic still does [@derived].

Methods that change the arithmetic itself, by having each token attend to only some others, are approximations with their own trade-offs. That is a different idea from FlashAttention, and it is easy to conflate the two.
:::

## What each cost depends on

| Cost | Grows with length as | What limits it |
| --- | --- | --- |
| Attention arithmetic over a whole sequence | square | arithmetic units [@derived] |
| Score matrix memory, standard method | square | memory capacity and traffic [@derived] |
| Score matrix memory, FlashAttention | not stored | on-chip memory size [@dao2022-flashattention] |
| KV cache size during generation | linear | memory capacity [@derived] |
| Attention per generated token | linear | memory bandwidth, reading the cache [@derived] |

The single phrase "quadratic attention" covers only the first two rows. Keeping the rows apart is most of what it takes to reason about long contexts.

::: box connects Where this connects
- The [transformer](#/chapters/transformer) chapter introduces attention and the causal mask.
- The [GPU](#/chapters/gpu) chapter explains on-chip memory and kernel fusion.
- The [memory deep dive](#/deep/memory-bound) explains why reading the cache dominates generation.
:::
