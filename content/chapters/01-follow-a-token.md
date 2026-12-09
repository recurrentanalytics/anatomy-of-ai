---
id: follow-a-token
title: Follow a token
number: 1
part: start
asOf: 2026-12
summary: One prompt, followed from the moment you press enter until the answer appears, through software, silicon, buildings and power lines. Every later chapter explains one stop on this path.
---

You type "The capital of France is" and press enter. A moment later the word "Paris" appears. This chapter follows what happens in between, stop by stop. It goes fast on purpose. The aim is a map, not mastery: every stop has its own chapter later, and the box at each stop says which.

We need a concrete model to follow, with sizes we can check. Most commercial chat models do not publish their designs. Llama 3 8B does: its makers published its layer count, its vector sizes and its vocabulary [@llama3-2024]. It is far smaller than the models behind large commercial chat services {as of 2026-12}, but it works the same way in every respect that matters here. Where the big systems differ, the text says so.

Follow along in the explorer. Each stage shows the sizes and times worked out from the published configuration.

{{explorer token-journey}}

## Stop 1: your words leave the building

Your text travels as ordinary internet traffic to a datacentre, a building full of computers. There it joins a queue. A server running the model rarely handles one request at a time. It gathers requests from many users into a batch and processes them together, for reasons that will become clear at stop 7.

Nothing about the model has happened yet. But already two of the atlas's themes are present: the speed of networks, and the economics of sharing one expensive machine between many people.

::: box connects Explained in
The chapter on [inference and serving](#/chapters/inference) covers queues and batching. The chapter on [interconnect and the datacentre](#/chapters/datacentre) covers the networks inside the building.
:::

## Stop 2: text becomes tokens

The model cannot read letters. A program called a [[tokenizer]] first cuts your text into [[token|tokens]]: whole common words, pieces of rarer words, punctuation marks. Each token is replaced by its number in a fixed list, the [[vocabulary]].

Llama 3 has a vocabulary of 128,000 tokens [@llama3-2024]. Its makers report that on English text the tokenizer averages 3.94 characters per token [@llama3-2024]. Our prompt has 24 characters, so it becomes roughly six tokens [@derived].

How is the list chosen? Most tokenizers use [[bpe|byte pair encoding]], which starts from single characters or bytes and repeatedly merges the most frequent adjacent pair into a new token [@sennrich2016-bpe]. Common words end up as one token. Rare words split into pieces. Languages that were rare in the data used to build the vocabulary split into more pieces, so the same sentence can cost more tokens in one language than in another. That has consequences for price and speed, because everything downstream is counted in tokens.

::: box connects Explained in
The chapter on [data and tokenisation](#/chapters/data-and-tokens) builds a tokenizer from scratch.
:::

## Stop 3: tokens become vectors

Each token number is now used to look up a row in a big table, the [[embedding]] table. The row is a [[vector]]: for Llama 3 8B, 4,096 numbers [@llama3-2024]. This is the model's first representation of each token. During training the rows were adjusted so that tokens used in similar ways end up with similar vectors.

::: box calc The embedding table
The table has one row per vocabulary entry and one column per vector entry: $128{,}000 \times 4{,}096 = 524{,}288{,}000$ numbers [@llama3-2024]. In BF16, at two bytes per number, that is about 1.05 GB [@derived]. Looking up our six tokens reads only six rows of it, about 49 KB [@derived].
:::

## Stop 4: through the layers

The vectors now pass through a stack of [[layer|layers]]. Llama 3 8B has 32 [@llama3-2024]. Every layer has the same design and its own weights. This design is the [[transformer]] [@vaswani2017].

Each layer does two things.

First, [[attention]]. Each token's vector gathers information from the vectors of the tokens before it. The vector for "is" can pull in information from "capital" and "France". This is the only place where tokens exchange information, and it is why the model can use context at all.

Second, the [[feed-forward|feed-forward block]]. Each token's vector is transformed on its own, through large [[matrix-multiplication|matrix multiplications]]. Llama 3 uses a variant called [[swiglu|SwiGLU]] [@llama3-2024], which has three weight matrices instead of two [@shazeer2020-glu]. Most of the model's weights sit here.

Each layer adds its result back onto the token's vector instead of replacing it. This running vector, passed from layer to layer, is called the [[residual-stream|residual stream]]. By the last layer, the vector for the final token "is" holds what the model needs to predict what comes next.

::: box calc Counting the weights of Llama 3 8B
The published configuration gives everything needed [@llama3-2024]: 32 layers, vectors of 4,096 numbers, a feed-forward width of 14,336, 32 attention heads, 8 key and value heads, and a vocabulary of 128,000.

**Attention.** Each head works on $4096 / 32 = 128$ numbers [@derived]. The query and output matrices are each $4096 \times 4096$, together $33{,}554{,}432$ weights [@derived]. The key and value matrices only need $8 \times 128 = 1024$ columns each, because the 32 query heads share 8 key and value heads, a design called [[gqa|grouped-query attention]] [@llama3-2024]. Together they hold $2 \times 4096 \times 1024 = 8{,}388{,}608$ weights [@derived].

**Feed-forward.** Three matrices of $4096 \times 14336$ give $176{,}160{,}768$ weights [@derived].

**One layer** therefore has about $218.1$ million weights, and 32 layers have about $6.98$ billion [@derived].

**Embeddings.** The input table has $524{,}288{,}000$ weights [@derived]. The output projection at the end, which turns the final vector back into one score per token, is the same size. Assuming it is a separate matrix, the two add about $1.05$ billion [@assume].

**Total:** about $8.03$ billion [@derived]. That matches the name "8B" [@llama3-2024]. Had we assumed the input and output tables were shared, we would get about $7.50$ billion, a worse match [@derived]. Small normalisation weights are ignored.
:::

::: deeper engineer
**Where the arithmetic goes.** For one new token, every weight except the embedding table is used in one multiply and one add, about $2 \times (8.03 - 0.52) \approx 15.0$ billion FLOPs [@derived]. Attention adds work that grows with the context: roughly $2 \times n_\text{layer} \times n_\text{ctx} \times d_\text{model}$ FLOPs, following Kaplan and colleagues [@kaplan2020]. With 1,000 tokens of context that is $2 \times 32 \times 1000 \times 4096 \approx 0.26$ billion more [@derived]. For short contexts the weights dominate. For very long contexts, attention catches up.

**Scaling inside attention.** Attention compares vectors with dot products and divides them by the square root of the head size before a softmax, because without it large dot products push the softmax into regions with extremely small gradients [@vaswani2017]. The transformer chapter derives why.
:::

::: deeper code
The configuration file of a Llama-style model on the Hugging Face hub carries these numbers under names like these:

```json cite=llama3-2024
{
  "num_hidden_layers": 32,
  "hidden_size": 4096,
  "intermediate_size": 14336,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "vocab_size": 128256
}
```

These are the values from the paper's table [@llama3-2024]. A released configuration file can differ from a paper's round numbers, for example by reserving extra vocabulary entries for special tokens, so read the file itself before relying on a figure. The code that uses these numbers, a loop over layers each calling attention and a feed-forward block, is short. What it hides is how the matrix products are split across chips and scheduled, which takes far more code than the model itself.
:::

::: box connects Explained in
The chapter on [neural networks](#/chapters/neural-networks) explains what a layer computes. The chapter on [attention and the transformer](#/chapters/transformer) explains attention in full, with a tiny model whose weights you can inspect.
:::

## Stop 5: one score for every possible next token

After the last layer, the final token's vector is multiplied by the output matrix. The result is one score, a [[logit]], for each of the 128,000 tokens in the vocabulary [@llama3-2024]. A [[softmax]] turns the scores into probabilities.

The model now has a [[probability-distribution|probability distribution]] over its whole vocabulary. "Paris" will be near the top. So will " Paris" with a leading space, which is a different token, and perhaps "the" as in "the city of Paris".

Picking a token from this distribution is called [[sampling]]. The simplest rule always takes the most likely token. Chat systems usually sample at random in proportion to the probabilities, after two adjustments. [[temperature|Temperature]] divides the scores before the softmax, sharpening or flattening the distribution [@holtzman2020-nucleus]. [[top-p|Top-p sampling]] keeps only the smallest set of most likely tokens whose probabilities add up to at least some threshold, and samples from those [@holtzman2020-nucleus]. Both trade predictability against variety. Neither changes what the model knows.

::: box confusion The model does not look up the answer
**The wrong idea:** somewhere inside the model is a fact, "the capital of France is Paris", which the model retrieves and prints.

**What is actually going on:** the model computes a probability for every possible next token from the vectors flowing through it. Facts seen often in training tend to produce sharp distributions with the right token on top, which is why the answer here is reliable. Facts seen rarely produce flatter distributions, and sampling from a flat distribution can produce a fluent wrong answer. There is no separate lookup step that could report "not found". The chapters on interpretability and evaluation look at what is known about how facts are stored.
:::

## Stop 6: one token at a time, and the KV cache

"Paris" is one token. To write a longer answer, the model appends the token it just chose to the input and runs again to choose the next one. It writes the whole answer this way, token by token, each step depending on all the earlier ones.

That would be wasteful if every step reprocessed the entire text. It does not. During attention, each layer computes a key and a value vector for every token. These depend only on that token and those before it, so they never change once computed. The system stores them in memory, in the [[kv-cache|KV cache]], and each new step only computes keys and values for the one new token.

So generation has two phases. In [[prefill]], the whole prompt goes through the model at once and fills the cache. In [[decode]], the model produces one token per step, each step reading the cache. Prefill handles many tokens per step and keeps the chip busy. Decode handles one token per user per step, which brings us to the GPU.

::: box calc The KV cache of Llama 3 8B
For every token, every layer stores one key and one value vector for each of its 8 key and value heads, each of 128 numbers [@llama3-2024]. In BF16, that is $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes per token, 128 KiB [@derived].

Llama 3 supports contexts of up to 128K tokens [@llama3-2024]. A conversation of 128,000 tokens therefore needs about $128000 \times 131072 \approx 16.8$ GB of cache [@derived], more than the 16 GB of the model's own weights in BF16 [@derived].

Grouped-query attention is why it is not worse. With a separate key and value head for each of the 32 query heads, the cache would be four times larger, about 67 GB for the same conversation [@derived].
:::

::: box connects Explained in
The chapter on [inference and serving](#/chapters/inference) is largely about managing this cache. A deep dive, "Hard ideas, slowly", is devoted to it.
:::

## Stop 7: inside the GPU

The weights and the cache live in the memory of a [[gpu|GPU]], a chip built to do huge amounts of arithmetic in parallel. A common choice is NVIDIA's H100. By NVIDIA's specification the H100 SXM has 80 GB of [[hbm|high-bandwidth memory]] and can read it at 3.35 terabytes per second [@nvidia-h100-page].

Here is the crucial fact about decoding. To produce one token, the model must use every weight once. So every weight must travel from memory into the chip's arithmetic units, for every step.

::: box calc How fast can one user's text appear?
Llama 3 8B has about 8.03 billion weights, so in BF16 its weights take about 16.06 GB [@derived].

Reading 16.06 GB at 3.35 TB/s takes $16.06 \times 10^9 / 3.35 \times 10^{12} \approx 4.8$ milliseconds [@derived]. That caps a single user at about 209 tokens per second, before counting the KV cache or any other overhead [@derived].

Now the arithmetic. One token needs about 15 billion FLOPs [@derived]. During Llama 3 training, H100s sustained about 400 teraFLOP/s [@llama3-2024]. At that rate the arithmetic takes about 38 microseconds, more than a hundred times less than the time spent reading the weights [@derived].

So for one user, the GPU's arithmetic units sit idle most of the time, waiting for data. Decoding is [[memory-bound]].
:::

This is why servers batch requests. Suppose 64 users are served together, each with 1,000 tokens of context [@assume]. Each step reads the weights once and uses them for all 64 tokens [@derived]. The cache for all 64 adds about 8.4 GB, so each step reads about 24.4 GB and takes about 7.3 milliseconds [@derived]. The server then produces about 8,770 tokens per second in total, about 137 for each user [@derived]. Each user gets their text a little more slowly, and the machine does about forty times more useful work [@derived].

::: box confusion A faster chip does not make one conversation proportionally faster
**The wrong idea:** a GPU with twice the FLOP/s will generate text twice as fast.

**What is actually going on:** generating for one user is limited by memory bandwidth, not arithmetic. Doubling the arithmetic rate barely changes the time per token if the bandwidth stays the same. Bandwidth, memory capacity and batching decide speed. This is why new chips are advertised with their memory bandwidth as prominently as their FLOP/s, and why the arithmetic figures need care: the H100's BF16 figure of 1,979 teraFLOP/s on NVIDIA's page is a peak with sparsity [@nvidia-h100-page], and real training reached 38% to 43% of the dense peak [@llama3-2024].
:::

A larger model makes everything harder. Llama 3 405B has about 406 billion weights by the same counting method, about 812 GB in BF16 [@derived]. That does not fit in the 80 GB that NVIDIA specifies for one H100 [@nvidia-h100-page]. It must be split across at least eleven GPUs just to hold the weights, and the GPUs must then exchange partial results at every layer [@derived].

::: box connects Explained in
The chapter on [GPU anatomy](#/chapters/gpu) explains memory, bandwidth and the roofline model that predicts when a computation is memory-bound. The chapter on [distributed training](#/chapters/distributed-training) explains how models are split across many GPUs.
:::

## Stop 8: the datacentre

GPUs are not used alone. In the cluster Meta used to train Llama 3, each server held eight H100 GPUs and two ordinary processors, and the eight GPUs were connected to each other by [[nvlink|NVLink]] [@llama3-2024], which NVIDIA specifies at up to 900 GB/s per GPU on the H100 SXM [@nvidia-h100-page]. Servers connect to each other through a separate, slower network. A large training job used up to 16,384 GPUs at once [@llama3-2024].

A serving cluster for a chat product is organised the same way, at a scale its operators rarely publish. Requests arrive, a scheduler assigns them to servers that hold the model, and the answer streams back. Around the servers are the parts of a datacentre that never appear in diagrams of neural networks: power distribution, backup power, cooling and the network.

Hardware fails at this scale. During one 54-day period of Llama 3 405B training, the job was interrupted 466 times, 419 of them unexpectedly, and about 78% of the unexpected interruptions were attributed to confirmed or suspected hardware problems [@llama3-2024]. A case study later in the atlas follows that run.

::: box connects Explained in
The chapter on [interconnect and the datacentre](#/chapters/datacentre) covers NVLink, networks, racks and cooling.
:::

## Stop 9: the power behind it

Every one of these steps uses electricity. By NVIDIA's specification, the H100 SXM is rated at up to 700 watts [@nvidia-h100-page].

::: box calc Energy for one token, as an upper bound
Suppose the GPU draws its full 700 W throughout [@assume]. For a single user, one decoding step of about 4.8 milliseconds uses at most $700 \times 0.0048 \approx 3.4$ joules [@derived]. Served in a batch of 64, one step of about 7.3 milliseconds uses at most about 5.1 joules, shared by 64 tokens: about 0.08 joules each [@derived].

What this leaves out: the processors, memory, network and storage around the GPU; cooling and power conversion in the building; idle time between requests; and the energy of prefill. It also assumes the GPU runs at its rated maximum, which overstates its draw while it waits on memory. The point of the calculation is the factor of about forty between serving one user and serving many, not the absolute numbers [@derived].
:::

Multiplied across millions of users and many buildings, these small numbers add up to a significant share of the demand growth on some electricity grids, and to some of the hardest planning problems in the industry. The chapter on energy and the grid works through what is known and what is not.

::: box connects Explained in
The chapter on [energy and the grid](#/chapters/energy) follows the power from chip to rack to building to grid.
:::

## Stop 10: back to you

The chosen token number goes back through the tokenizer in reverse and becomes text. Chat systems usually stream each token to you as soon as it is chosen, which is why answers appear word by word. The loop of stops 4 to 7 repeats until the model produces a special token meaning "end of answer", or hits a length limit.

## The path in one table

| Stop | What happens | Where it is explained |
|---|---|---|
| Network | Your text reaches a datacentre and joins a batch | [Inference](#/chapters/inference), [Datacentre](#/chapters/datacentre) |
| Tokenizer | Text is cut into tokens from a fixed vocabulary | [Data and tokenisation](#/chapters/data-and-tokens) |
| Embedding | Each token becomes a vector | [Transformer](#/chapters/transformer) |
| Layers | Attention mixes tokens, feed-forward blocks transform them | [Neural networks](#/chapters/neural-networks), [Transformer](#/chapters/transformer) |
| Sampling | Scores become probabilities and one token is chosen | [Transformer](#/chapters/transformer) |
| KV cache | Earlier tokens' keys and values are kept, not recomputed | [Inference](#/chapters/inference) |
| GPU | Weights stream from memory for every step | [GPU anatomy](#/chapters/gpu) |
| Datacentre | Servers, networks and cooling around the GPUs | [Datacentre](#/chapters/datacentre) |
| Power | Every step draws electricity from the grid | [Energy](#/chapters/energy) |

::: box why Why follow a single token
Almost every claim about AI is a claim about one of these stops. "Models are getting cheaper" is about stops 6 and 7. "AI needs new power plants" is about stops 8 and 9. "The model knows facts" is about stops 4 and 5. Knowing where a claim sits on the path tells you which chapter has the tools to check it.
:::

## What ages fastest

The path itself has been stable since the transformer appeared in 2017 [@vaswani2017]. The sizes have not. Llama 3 was described in 2024 [@llama3-2024], and the H100 is the GPU it was trained on [@llama3-2024]. Both are snapshots {as of 2026-12}. Newer chips have more memory and bandwidth, and newer models use more efficient attention, mixtures of experts and lower-precision formats. When you meet a speed or a cost, ask which model, which chip, which batch size and which date it belongs to.
