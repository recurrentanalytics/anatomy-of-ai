---
id: transformer
title: The transformer
number: 5
part: model
asOf: 2026-12
summary: The design inside every large language model. Tokens become vectors, attention lets them share information, feed-forward blocks transform them, and the last vector becomes a probability for every possible next token.
---

The previous chapters built every part except one. A plain neural network processes each input on its own. But the meaning of a word depends on the words around it: "bank" means something different after "river" than after "savings". A language model needs a way for tokens to exchange information. The [[transformer]], introduced in 2017 [@vaswani2017], provides it with a mechanism called [[attention]].

This chapter walks through one transformer from input to output, using Llama 3 8B for real sizes. It is the same route as chapter 1, now with the machinery visible.

## The shape of the whole thing

A transformer language model does four things in order:

1. **Embed.** Look up a vector for each token.
2. **Repeat a layer many times.** Each [[layer]] has two parts: attention, which moves information between tokens, and a [[feed-forward|feed-forward block]], which transforms each token's vector on its own.
3. **Unembed.** Turn the final vector at the last position into a score, a [[logit]], for every token in the vocabulary.
4. **Sample.** Turn the scores into probabilities and choose the next token.

Llama 3 8B has 32 layers, vectors of 4,096 numbers, and a vocabulary of 128,000 tokens [@llama3-2024]. Everything below happens once in each layer, 32 times per token [@llama3-2024].

## Embedding: from ids to vectors

The tokenizer turns text into integer ids. The first layer of the model is a table with one row per token in the vocabulary. Each row is a vector, and the model replaces each id with its row. The table is learned during training like every other weight. Tokens used in similar ways end up with similar vectors, because that helps the model predict.

::: box calc The size of the table
Llama 3's vocabulary has 128,000 tokens and each vector has 4,096 numbers [@llama3-2024]. The table holds $128{,}000 \times 4{,}096 \approx 524$ million numbers [@derived]. In BF16, at two bytes each, that is about 1 GB [@derived], for a lookup that involves no arithmetic at all.
:::

## The residual stream

Here is the idea that makes the rest easy to picture. Each token has a running vector, the [[residual-stream|residual stream]]. Every attention block and every feed-forward block reads from this vector, computes something, and adds its result back. Nothing overwrites the stream; each block makes an addition to it.

$$
x \leftarrow x + \text{Attention}(\text{Norm}(x)), \qquad x \leftarrow x + \text{FeedForward}(\text{Norm}(x))
$$

These additions are called residual connections, and the original transformer used them around every block [@vaswani2017]. They matter for training: the gradient can flow straight back along the stream through all the layers, so very deep stacks remain trainable. The normalisation, RMSNorm in recent models, keeps the vector's size in range as additions accumulate, as the chapter on neural networks described.

## Attention

Attention is how a token gathers information from earlier tokens. Each token's vector is multiplied by three learned matrices to make three new vectors:

- a **query**: what this token is looking for;
- a **key**: what this token offers to others who are looking;
- a **value**: what this token passes on if someone attends to it.

To update one token, compare its query with every key by a [[dot-product|dot product]]. A large dot product means a good match. Divide the scores by the square root of the vector length, turn them into weights with a [[softmax]], and take the weighted average of the values [@vaswani2017]:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V
$$

The result is added to the token's residual stream. In one step, each token has pulled in a mixture of information from the tokens it found relevant.

::: box calc Attention by hand
One query, two keys, each with two numbers ($d_k = 2$) [@assume]. The query is $(1, 0)$, key A is $(1, 0)$ and key B is $(0, 1)$ [@assume].

The scores are $q \cdot k_A = 1$ and $q \cdot k_B = 0$ [@derived]. Divided by $\sqrt{2} \approx 1.414$, they become $0.707$ and $0$ [@derived].

The softmax gives $e^{0.707} / (e^{0.707} + e^{0}) = 2.03 / 3.03 \approx 0.67$ for A and $0.33$ for B [@derived].

So the output is two thirds of A's value plus one third of B's [@derived]. Double the query to $(2, 0)$ and A's share rises to about $0.80$ [@derived]: stronger queries make sharper choices.
:::

The explorer below does exactly this for a short sentence, with two-number vectors set by hand so you can see them. Click a word to make it the one that is looking.

{{explorer attention}}

{{explorer attention preset="sharp"}}

::: box why Why divide by the square root?
The dot product of two vectors adds up one product per entry. With longer vectors the sum, and so the spread of the scores, grows. Large scores push the softmax towards giving all the weight to one token, where its gradients become extremely small and learning stalls. Dividing by $\sqrt{d_k}$ keeps the scores in a range where the softmax still learns [@vaswani2017].
:::

### The causal mask

A language model is trained to predict each next token. If a token could attend to the tokens after it, it could simply read the answer. So attention in a language model is masked: scores for later positions are set to minus infinity before the softmax, which gives them a weight of exactly zero [@vaswani2017]. This is the [[causal-mask|causal mask]].

{{explorer attention preset="mask"}}

The mask has a large practical benefit. In training, the model makes a prediction at every position of a sequence at once, all in parallel, each seeing only its own past. One sequence of 8,192 tokens gives 8,192 training examples in one pass [@derived].

### Many heads

One attention operation can only produce one weighted average per token. Real layers run several in parallel, each an [[attention-head|attention head]] with its own query, key and value matrices, and concatenate their outputs [@vaswani2017]. Different heads learn to look for different things. The original transformer used 8 heads [@vaswani2017]; Llama 3 8B uses 32 query heads, each working with vectors of $4{,}096 / 32 = 128$ numbers [@llama3-2024].

Llama 3 shares keys and values between groups of heads: its 32 query heads use only 8 sets of keys and values [@llama3-2024]. This is [[gqa|grouped-query attention]]. It shrinks the memory needed to store keys and values during generation, with quality close to giving every head its own [@ainslie2023-gqa]. The chapter on inference shows why that memory matters so much.

### Position

Attention, as described, ignores order. The scores depend on what the query and keys contain, not where the tokens are. "The dog bit the man" and "The man bit the dog" would look the same. So position must be added.

The original transformer added a fixed pattern of sine waves to each embedding [@vaswani2017]. Many recent models use [[rope|rotary position embedding]] instead, Llama 3 among them [@llama3-2024]. RoPE rotates each query and key by an angle that depends on its position. The dot product of two rotated vectors then depends on the difference between their angles, so attention sees how far apart two tokens are [@su2021-rope].

::: box confusion Attention weights are not explanations
**The wrong idea:** to see why a model produced an answer, look at which tokens it paid attention to.

**What is actually going on:** an attention weight says how much of one token's value went into another's update, in one head of one layer. But the value is itself a mixture built by earlier layers, there are many heads in every layer, and the feed-forward blocks transform everything between them. A token can receive high attention and contribute little, or influence the output through a chain of other tokens. Attention patterns are clues worth studying, and the chapter on interpretability covers better tools, but they are not a readout of the model's reasons.
:::

## The feed-forward block

After attention, each token's vector passes through a feed-forward block on its own, with no mixing between tokens. In Llama 3 it is a [[swiglu|SwiGLU]] block [@llama3-2024]: two matrices widen the vector from 4,096 to 14,336 numbers, one of the results gates the other through an activation, and a third matrix brings it back to 4,096 [@shazeer2020-glu].

This is where most of the parameters are, and where much of what a model knows seems to be stored. A useful if rough picture: attention decides what information to gather, and the feed-forward block decides what to do with it.

::: box calc Where the parameters are in one layer
For one layer of Llama 3 8B, with vectors of 4,096, a feed-forward width of 14,336, and 8 key-value heads of 128 numbers each [@llama3-2024]:

- Query and output matrices: $2 \times 4{,}096 \times 4{,}096 \approx 33.6$ million [@derived].
- Key and value matrices: $2 \times 4{,}096 \times 1{,}024 \approx 8.4$ million [@derived].
- Feed-forward: $3 \times 4{,}096 \times 14{,}336 \approx 176.2$ million [@derived].

That is about 218 million per layer, of which 81% is the feed-forward block [@derived]. Thirty-two layers give 6.98 billion; the input and output tables add about 1.05 billion; the total is about 8.03 billion [@derived], matching the model's name.
:::

## From the last vector to the next token

After the last layer, the model takes the final vector at the last position, normalises it, and multiplies it by an output matrix with one row per vocabulary entry. That gives 128,000 logits [@llama3-2024]. The softmax turns them into probabilities. Then the model chooses.

Always taking the most likely token, greedy decoding, tends to produce dull and repetitive text. Sampling at random from the full distribution occasionally picks something absurd from the long tail of unlikely tokens. Two settings sit between [@holtzman2020-nucleus]:

- [[temperature|Temperature]] divides the logits before the softmax. Below one it sharpens the distribution; above one it flattens it.
- [[top-p|Top-p]], or nucleus sampling, keeps only the smallest set of most likely tokens whose probabilities add up to at least $p$, and samples among them.

{{explorer sampling}}

{{explorer sampling preset="nucleus"}}

::: box confusion The model does not plan a whole answer and then type it
**The wrong idea:** the model composes its answer internally and then outputs it word by word.

**What is actually going on:** each forward pass produces one probability distribution for one next token. The chosen token is appended to the input and the whole process runs again. There is no hidden draft. The model's internal vectors can carry information that is useful for later words, since later positions read them through attention, but the output is still committed one token at a time, and a different random choice early on leads to a different answer.
:::

## What attention costs

Attention is the only part of the layer whose cost grows with the length of the context. Every new token compares its query with the key of every earlier token.

::: box calc When does attention dominate?
Kaplan and colleagues estimate the forward pass at about $2N + 2 n_\text{layer} n_\text{ctx} d_\text{model}$ FLOPs per token, where the second term is attention's comparison with the context [@kaplan2020]. Per layer, compare $2 n_\text{ctx} d_\text{model}$ with twice the layer's parameters [@derived].

For Llama 3 8B, one layer has about 218 million parameters [@derived], so the fixed part is about 436 million FLOPs per token [@derived].

At a context of 8,192 tokens, the attention term is $2 \times 8{,}192 \times 4{,}096 \approx 67$ million FLOPs, about 15% of the fixed part [@derived]. At 128,000 tokens it is about 1.05 billion, more than twice the fixed part [@derived]. Counting the weighted average of the values as well as the scores doubles the attention term [@derived], which makes the point stronger.

Kaplan's rule of thumb is that the context term is small whenever $d_\text{model}$ is larger than $n_\text{ctx} / 12$ [@kaplan2020]. For Llama 3 8B that means contexts up to about 49,000 tokens [@derived].
:::

This is why long contexts are expensive, and why so much engineering goes into attention: grouped keys and values, memory-efficient kernels, and caching, which the inference chapter covers.

::: deeper engineer
**Matrix shapes for one layer, one sequence.** With $s$ tokens and $d = 4{,}096$, the input is $s \times d$ [@llama3-2024]. Multiplying by $W_Q$ ($d \times d$), $W_K$ and $W_V$ ($d \times 1{,}024$ each) gives $Q$, $K$ and $V$ [@derived]. Reshape $Q$ into 32 heads of 128 and $K$ and $V$ into 8 heads of 128; each key-value head serves 4 query heads [@llama3-2024]. Each head computes an $s \times s$ score matrix, masks the upper triangle, applies the softmax row by row, and multiplies by its $s \times 128$ values [@derived]. The 32 head outputs [@llama3-2024] are concatenated back to $s \times d$ and multiplied by $W_O$.

**The score matrix is the memory problem.** At $s = 8{,}192$, one head's score matrix has $8{,}192^2 \approx 67$ million entries [@derived]; across 32 heads in BF16 that is about 4.3 GB per layer if stored whole [@derived]. Memory-efficient attention kernels never store it. They process blocks of keys at a time, keeping a running maximum and sum for the softmax, so the result is exact but the full matrix never exists in memory.

**Pre-norm.** The original transformer normalised after each residual addition [@vaswani2017]. Many later models normalise the input to each block instead, as in the equation above, which tends to train more stably in deep stacks.

**Llama 3 masks across documents.** Training sequences are packed with several documents. Llama 3 uses an attention mask that stops tokens attending across document boundaries within a sequence [@llama3-2024].
:::

::: deeper code
A minimal causal attention layer in PyTorch, the core of every transformer:

```python cite=vaswani2017
import torch, torch.nn.functional as F

def causal_self_attention(x, Wq, Wk, Wv, Wo, n_heads):
    s, d = x.shape                       # tokens, model width
    h = d // n_heads                     # width of each head
    q = (x @ Wq).view(s, n_heads, h).transpose(0, 1)   # heads, s, h
    k = (x @ Wk).view(s, n_heads, h).transpose(0, 1)
    v = (x @ Wv).view(s, n_heads, h).transpose(0, 1)
    scores = q @ k.transpose(-2, -1) / h ** 0.5        # heads, s, s
    mask = torch.triu(torch.ones(s, s, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))   # no looking ahead
    out = F.softmax(scores, dim=-1) @ v                # heads, s, h
    return out.transpose(0, 1).reshape(s, d) @ Wo
```

Real implementations add batching, grouped keys and values, rotary position embedding, and a fused kernel in place of the three lines in the middle. PyTorch's `F.scaled_dot_product_attention` with `is_causal=True` replaces those lines with an optimised version.
:::

::: box history From translation to everything
The transformer was introduced in 2017 for machine translation, with an encoder that read the source sentence and a decoder that wrote the translation [@vaswani2017]. Its base model trained in 12 hours on eight GPUs [@vaswani2017]. Language models kept only the decoder half, with its causal mask, and scaled it up. The basic design of attention, feed-forward blocks and residual connections has changed remarkably little since; most changes are refinements such as RMSNorm, SwiGLU, rotary positions and grouped keys and values {as of 2026-12}.
:::

::: box connects Where this goes next
- The [scaling laws](#/chapters/scaling-laws) chapter asks how quality grows with the size of this machine and its data.
- The [GPU](#/chapters/gpu) chapter shows why its matrix products run so fast, and why attention's memory traffic is harder.
- The [inference](#/chapters/inference) chapter caches keys and values so each new token is cheap.
:::

## What ages fastest

The skeleton described here has been stable for years. Details change from model to model: normalisation, activation, position encoding, attention variants, and the mix of dense and sparse layers covered in the case studies {as of 2026-12}. The sizes quoted are Llama 3's because they are published; many commercial models do not disclose theirs.
