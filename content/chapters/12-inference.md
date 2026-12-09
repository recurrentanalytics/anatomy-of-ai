---
id: inference
title: Inference and serving
number: 12
part: machine
asOf: 2026-12
summary: Running a trained model for many users at once. Why generating text is limited by memory, how the KV cache fills it, and the tricks that serve more people faster, from batching to quantisation and speculative decoding.
---

Training happens once. Inference, running the trained model to answer requests, happens every time anyone uses it. A popular model may answer millions of requests, so the cost and speed of serving matter as much as the cost of training.

Serving is a different engineering problem from training. There is no backward pass and no optimizer state, but answers must arrive quickly, requests come and go at random, and each conversation carries its own growing memory. This chapter follows one request through a server and then looks at how servers handle many at once.

## Two stages: prefill and decode

A request has two stages, which load the GPU in opposite ways.

**[[prefill|Prefill]].** The model reads the whole prompt. All its tokens are known, so they go through the model together, as one large batch of matrix multiplications. This is like training's forward pass, and like training it keeps the GPU's arithmetic units busy. The time it takes is the wait before the first word appears, often called time to first token.

**[[decode|Decode]].** The model then generates the answer one token at a time. Each new token depends on the one before, so each step processes a single token per conversation. As the GPU chapter showed, a single row multiplied by a weight matrix does about one operation per byte read, far below what the GPU needs to keep its arithmetic busy. Decode is limited by memory bandwidth.

::: box calc How fast can one user get tokens?
Llama 3 8B has about 8 billion parameters [@llama3-2024]. In BF16 the weights take about 16 GB [@derived]. Every decode step must read all of them from memory.

An H100's memory bandwidth is up to 3.35 TB/s according to NVIDIA's specification [@nvidia-h100-page]. So one step takes at least $16 / 3{,}350 \approx 4.8$ ms, and one user can get at most about 200 tokens per second [@derived].

The arithmetic for that step is about two operations per parameter, $1.6 \times 10^{10}$ FLOPs [@derived]. At the dense BF16 peak of 989 TFLOP/s [@shah2024-fa3] it would take about 0.016 ms [@derived]. The GPU spends roughly three hundred times longer waiting for memory than computing [@derived].
:::

{{explorer serving}}

## The KV cache

Attention lets each new token look back at every earlier one. To avoid recomputing the keys and values of the whole conversation at every step, the model stores them. This store is the [[kv-cache|KV cache]], and it grows by one entry per token, in every layer.

::: box calc The KV cache of Llama 3 8B
Llama 3 8B has 32 layers, 32 query heads and 8 key and value heads, with a model dimension of 4,096 [@llama3-2024]. Each head has $4{,}096 / 32 = 128$ dimensions [@derived]. Per token, the cache holds a key and a value for each of the 8 key-value heads in each layer [@llama3-2024]:

$$
2 \times 32 \times 8 \times 128 \times 2 \text{ bytes} = 131{,}072 \text{ bytes} \approx 0.13 \text{ MB}
% [@derived]
$$

A conversation of 4,096 tokens needs about 0.54 GB [@derived]. At 131,072 tokens, about Llama 3's longest context of 128K [@llama3-2024], it needs about 17 GB [@derived], more than the 16 GB of weights.

Without [[gqa|grouped-query attention]], with a key and value head for each of the 32 query heads, the cache would be four times larger [@derived]. Sharing heads is one of the main reasons modern models use GQA [@ainslie2023-gqa].
:::

{{explorer serving preset="long"}}

The KV cache is the main reason serving needs memory beyond the weights. When vLLM's authors served a 13 billion parameter model on a 40 GB A100, the weights took 65% of memory and the KV cache more than 30% [@kwon2023-vllm].

## Batching

The fix for memory-bound decode is to serve many conversations at once. In each decode step the weights are read once and applied to one new token from each conversation in the batch. The reading cost is shared, so more tokens come out of each pass through memory.

::: box calc What batching buys
Serve 64 conversations of 4,096 tokens with Llama 3 8B on one H100 [@assume]. The KV cache totals $64 \times 0.54 \approx 34$ GB [@derived]. Each step now reads the 16 GB of weights plus 34 GB of cache, about 50 GB, taking at least 15 ms at 3.35 TB/s [@derived].

That step produces 64 tokens, so the server's total rises to about 4,250 tokens per second, about twenty times more than with one user [@derived]. Each user, though, gets about 66 tokens per second instead of 200 [@derived].

The batch cannot grow forever. With 80 GB of memory per GPU [@llama3-2024], about 64 GB is left beside the weights, enough for about 119 conversations of this length [@derived].
:::

{{explorer serving preset="batch"}}

::: box confusion Faster for the server is not faster for you
A provider's figure for tokens per second can mean two very different things. Throughput is the total across all users: what the hardware produces and what the provider pays for. Latency is what one user experiences: the wait for the first token and the speed of the rest.

Batching raises throughput and worsens latency. The worked example above gives twenty times the throughput while each user gets tokens three times more slowly [@derived]. Every serving system chooses a point on this trade-off. Cheap bulk services batch heavily. Interactive services batch less to stay responsive.
:::

### Continuous batching

Requests arrive at random times and their answers have very different lengths. If a batch starts and ends together, short answers wait for long ones and new requests wait for the whole batch. Modern servers use [[continuous-batching|continuous batching]]: after every step, finished requests leave the batch and waiting ones join it. A new request then waits for one step, not for a whole batch to finish, and no one's input has to be padded to match the others [@kwon2023-vllm].

### Paging the KV cache

Continuous batching makes memory management hard. Each conversation's cache grows by an unknown amount, and conversations start and stop all the time. Early systems reserved a contiguous block for each request's maximum possible length. vLLM's authors measured that in such systems only 20.4% to 38.2% of KV cache memory held actual tokens; the rest was reserved space or gaps between allocations [@kwon2023-vllm].

[[paged-attention|PagedAttention]] borrows the operating system's answer: virtual memory. The cache is split into small fixed-size blocks that can sit anywhere in memory, allocated as the conversation grows. Waste falls to a few percent, more conversations fit, and vLLM reported 2 to 4 times the throughput of earlier systems at the same latency [@kwon2023-vllm].

{{explorer serving preset="full"}}

## Quantisation

If decode is limited by reading bytes, storing fewer bytes per number makes it faster. [[quantisation|Quantisation]] stores weights, and sometimes activations and the KV cache, in fewer bits: [[fp8|FP8]] uses one byte instead of BF16's two, and four-bit formats use half a byte.

::: box calc Fitting Llama 3 405B on one server
In BF16, Llama 3 405B's weights take about 810 GB [@derived]. A server of eight H100s has $8 \times 80 = 640$ GB [@derived]. The model does not fit, so Meta served it in BF16 across two servers, 16 GPUs [@llama3-2024].

In FP8 the weights take about 405 GB [@derived], which fits on one server with room left for the KV cache.
:::

{{explorer serving preset="fp8"}}

Quantisation is not free. Meta quantised most of the feed-forward weights and activations of Llama 3 405B to FP8, which cover roughly half of inference compute, but left attention and the first and last layers in higher precision [@llama3-2024]. They computed separate scale factors for each row of a matrix, and capped the scale factors to stop rare large values from causing errors [@llama3-2024]. They reported up to 50% higher throughput in the prefill stage [@llama3-2024].

::: box confusion Benchmarks can miss the damage from quantisation
It is tempting to check a quantised model on standard benchmarks and, if the scores hold, call it done. Meta found that benchmarks suggested FP8 was on par with BF16 even without their fixes, yet without capping the scale factors the model occasionally produced corrupted responses [@llama3-2024].

They judged the final version instead by comparing reward-model scores on 100,000 responses from each version, which showed very limited impact [@llama3-2024]. A benchmark average can hide rare failures that real users will hit.
:::

## Speculative decoding

Because decode leaves the arithmetic units mostly idle, a model can check several tokens in roughly the time it takes to produce one. [[speculative-decoding|Speculative decoding]] exploits this [@leviathan2023-speculative]:

1. A small, fast draft model guesses the next few tokens, say $\gamma$ of them.
2. The large model processes all the guesses in one pass, which costs about the same as one ordinary step when decode is memory-bound.
3. It keeps each guess it agrees with, up to the first disagreement, and replaces that one with its own choice.

A special acceptance rule guarantees the output has exactly the same distribution as the large model alone [@leviathan2023-speculative]. The speed-up depends on how often guesses are accepted. If each is accepted with probability $\alpha$, the expected number of tokens per run of the large model is

$$
\frac{1 - \alpha^{\gamma+1}}{1 - \alpha}
% [@leviathan2023-speculative]
$$

::: box calc A worked speed-up
With $\alpha = 0.75$ and $\gamma = 7$ [@leviathan2023-speculative], each run of the large model yields on average $(1 - 0.75^8)/(1 - 0.75) \approx 3.6$ tokens [@derived].

The draft is not free. If one run of the draft takes 2% as long as a run of the large model [@leviathan2023-speculative], the seven guesses add 14%, and the speed-up is $3.6 / 1.14 \approx 3.2$ [@derived]. The paper predicted 3.2 for this setting and measured 3.4 [@leviathan2023-speculative].
:::

{{explorer speculative}}

The cost is extra arithmetic: rejected guesses are computed and thrown away. In the poor-draft setting below, the server does about four times the arithmetic of ordinary decoding to go less than twice as fast [@derived]. That trade suits a memory-bound server with idle arithmetic, and works against one that is already busy.

{{explorer speculative preset="poor"}}

## Splitting a model for serving

A model too large for one GPU is split, as in training, but the balance changes. Meta served Llama 3 405B in BF16 with tensor parallelism across the eight GPUs of each server and pipeline parallelism across two servers [@llama3-2024]. In training, the pipeline bubble is a serious cost. In inference there is no backward pass and no flush at the end of a step, so micro-batches can flow through continuously, and Meta found micro-batching improved throughput [@llama3-2024].

::: deeper engineer
**Prefill and decode compete.** A long prompt's prefill can occupy a GPU for long enough to stall every conversation that is decoding on it. Two common remedies are to split long prefills into chunks interleaved with decode steps, or to run prefill and decode on different GPUs and move the KV cache between them.

**Sharing the cache.** Many requests begin with the same text, such as a long system prompt. With paged blocks, they can share the cache for that common prefix instead of storing copies. The same applies to beam search, which explores several candidate answers that share most of their tokens; vLLM's authors reported memory savings of up to 55% there [@kwon2023-vllm].

**Choosing the draft length.** The best number of drafted tokens depends on the acceptance rate and the draft's cost, and the paper finds it numerically [@leviathan2023-speculative].
:::

::: deeper code
The KV cache in a decode loop, in PyTorch-style pseudocode. Each step feeds only the newest token and appends its keys and values:

```python cite=assume
cache = model.prefill(prompt_tokens)   # keys and values for the whole prompt
token = sample(model.last_logits)
output = [token]

while token != EOS and len(output) < max_new:
    logits, k, v = model.step(token, cache)  # one token in, attends to everything cached
    cache.append(k, v)                      # the cache grows by one entry per layer
    token = sample(logits)
    output.append(token)
```

A batching server runs the same loop for many conversations at once, gathering each one's cache blocks inside the attention kernel.
:::

::: box history From one request to thousands
Early transformer serving ran requests in fixed batches, padded to equal length. Iteration-level scheduling, which changes the batch after every step, followed with the Orca system, published in 2022 and described in the vLLM paper [@kwon2023-vllm]. Speculative decoding was published at the end of 2022 [@leviathan2023-speculative], and vLLM's PagedAttention in 2023 [@kwon2023-vllm]. These ideas are now standard in open serving software {as of 2026-12}.
:::

::: box why Why this matters
Most of a widely used model's lifetime compute may go to serving, not training, and serving cost sets the price of every answer. The techniques in this chapter, batching, paging, quantisation and speculation, decide how many users a GPU can carry and how quickly each one is answered.
:::

::: box connects Where this goes next
- The [economics](#/chapters/economics) chapter turns tokens per second per GPU into a cost per million tokens.
- The [energy](#/chapters/energy) chapter asks how much electricity answering a request uses.
- The [GPU](#/chapters/gpu) chapter explains why decode is memory-bound, using the roofline.
:::

## What ages fastest

Serving software changes month by month, and providers rarely publish how they serve their models {as of 2026-12}. Figures here come from published papers and open models, measured on particular hardware. The underlying constraints, memory bandwidth for decode and memory capacity for the cache, change only with new hardware.
