---
id: foundations
title: Foundations
number: 0
part: start
asOf: 2026-12
summary: The handful of mathematical ideas everything else rests on, and a feel for the enormous numbers involved. No background needed beyond arithmetic.
---

Everything in this atlas, from a single neuron to a building full of chips, comes down to a few ideas. You need lists of numbers and tables of numbers. You need one operation that combines them, and a way to turn scores into probabilities. You need slopes, and how slopes combine. You need to know how a computer stores a number, because that decides how much memory and electricity a model needs. And you need a feel for scale, because the numbers in this field are large enough to defeat intuition.

This chapter builds each of those from scratch. Each section ends with something you can calculate by hand. If a section feels slow, skim it. If it feels fast, slow down: everything later leans on it.

## Lists of numbers: vectors

A [[vector]] is an ordered list of numbers. That is all. The list $(1, 2, 3)$ is a vector with three entries [@assume]. We say it has three dimensions, but nothing mysterious is meant by that: it just has three slots.

Why should a language model care about lists of numbers? Because a computer can only do arithmetic, so everything a model handles must become numbers first. A word, or a piece of a word, is turned into a long vector. In Llama 3 8B, a published open model we will use as a running example, each of these vectors has 4,096 entries [@llama3-2024]. No single entry means "noun" or "French". The meaning is spread across all of them, and only the pattern as a whole carries it.

The most useful thing you can do with two vectors is the [[dot-product|dot product]]. Multiply the entries position by position, then add the results up.

::: box calc A dot product by hand
Take $a = (1, 2, 3)$ and $b = (4, -1, 2)$ [@assume]. Multiply position by position: $1 \times 4 = 4$, $2 \times (-1) = -2$ and $3 \times 2 = 6$ [@derived]. Add them: $4 - 2 + 6 = 8$ [@derived]. The dot product is a single number.
:::

The dot product is large and positive when two vectors point in a similar direction, near zero when they are unrelated, and negative when they point in opposite directions. That makes it a measure of similarity. Much of what a model does is ask, over and over, "how similar is this vector to that one?"

## Tables of numbers: matrices

A [[matrix]] is a rectangular table of numbers, with rows and columns. A table with two rows and three columns is called a two by three matrix, written $2 \times 3$ [@assume].

Multiplying a matrix by a vector means taking the dot product of each row with the vector. Each row produces one number, so the result is a new vector with one entry per row.

::: box calc A matrix times a vector
Let the matrix have rows $(1, 0, 2)$ and $(0, 3, 1)$, and let the vector be $(1, 2, 3)$ [@assume]. The first row gives $1 + 0 + 6 = 7$ [@derived]. The second row gives $0 + 6 + 3 = 9$ [@derived]. The result is the vector $(7, 9)$ [@derived]. A vector with three entries went in and a vector with two came out.
:::

This is the key move. A matrix is a machine that turns one vector into another. The numbers in the matrix decide how. In a neural network those numbers are the [[parameter|weights]], and learning means adjusting them until the machine turns inputs into useful outputs.

A [[tensor]] is the general name for these tables: a vector has one dimension, a matrix has two, and a stack of matrices has three. Code for deep learning calls all of them tensors.

## Matrix multiplication, the core operation

Multiplying two matrices extends the same idea. Each row of the first matrix takes a dot product with each column of the second. If the first matrix is $m \times k$ and the second is $k \times n$, the result is $m \times n$ [@derived]. The inner sizes must match, because each dot product pairs up $k$ entries.

[[matrix-multiplication|Matrix multiplication]] is the operation that dominates the arithmetic of language models. Almost every step of a transformer is one. Count the work and you know most of what a model costs.

Here is how to count it. The result has $m \times n$ entries. Each is a dot product of length $k$, which needs $k$ multiplications and about $k$ additions. So the whole product needs about $2mnk$ arithmetic operations [@derived]. Each of these is called a [[flop|FLOP]], a floating-point operation.

::: box calc One step of Llama 3 8B, counted by hand
Inside each layer of Llama 3 8B, every token's vector of 4,096 numbers is multiplied by matrices with 4,096 rows [@llama3-2024]. Take one such matrix of size $4096 \times 4096$ and one token, so $m = 1$ and $k = n = 4096$ [@llama3-2024].

The count is $2 \times 1 \times 4096 \times 4096 = 33{,}554{,}432$, about 33.6 million FLOPs [@derived].

For a prompt of 1,000 tokens, $m = 1000$, and the same matrix costs about 33.6 billion FLOPs [@assume].

A useful shortcut follows. Each weight in a matrix is used in exactly one multiplication and one addition per token, so a model with $N$ weights needs about $2N$ FLOPs per token [@kaplan2020]. Llama 3 8B has about 8 billion weights, so each token costs about 16 billion FLOPs [@derived].
:::

::: deeper engineer
**Arithmetic and memory traffic.** A matrix product reads $mk + kn$ numbers and writes $mn$, but does $2mnk$ FLOPs [@derived]. The ratio of FLOPs to bytes moved is called arithmetic intensity. For two square $n \times n$ matrices it grows in proportion to $n$, because the work grows as $n^3$ while the data grows as $n^2$ [@derived]. Big products therefore keep a chip's arithmetic units busy, while a product with $m = 1$, one token at a time, spends most of its time waiting for weights to arrive from memory [@derived]. That single fact explains why generating text one token at a time is slow, and why the chapters on GPUs and inference are mostly about memory.

**Why the count is "about".** A dot product of length $k$ needs $k$ multiplications but only $k - 1$ additions [@derived]. Hardware usually performs a fused multiply-add, which does both in one instruction and is counted as two FLOPs. For large $k$ the difference vanishes, so everyone writes $2mnk$ [@derived].
:::

::: deeper code
In PyTorch, matrix multiplication is the `@` operator.

```python cite=llama3-2024
import torch

x = torch.randn(1, 4096, dtype=torch.bfloat16)     # one token's vector
W = torch.randn(4096, 4096, dtype=torch.bfloat16)  # one weight matrix
y = x @ W                                          # 2 * 1 * 4096 * 4096 FLOPs
print(y.shape)                                     # torch.Size([1, 4096])
```

A layer in a model definition usually looks like `nn.Linear(4096, 4096)`, which stores the matrix and applies it. What the line hides is everything that makes it fast: which GPU routine runs, whether it uses the special matrix units called tensor cores, how the numbers are tiled through the chip's memory, and in what precision the sums are accumulated. Two lines that look identical in Python can differ in speed by a large factor depending on shapes and data types.
:::

## Scores into probabilities: softmax

A language model does not output a word. For every possible next token it outputs a score, called a [[logit]]. Llama 3 has a vocabulary of 128,000 tokens, so each step produces 128,000 scores [@llama3-2024]. Scores can be any number, positive or negative. To choose a token we need [[probability-distribution|probabilities]]: numbers between zero and one that add up to one.

[[softmax|Softmax]] does that conversion. Raise the mathematical constant $e$ to the power of each score, which makes every value positive and stretches the gaps between them. Then divide each result by their sum, so they add up to one.

::: box calc Softmax by hand
Suppose there are three possible tokens with scores $2$, $1$ and $0$ [@assume].

Exponentiate: $e^2 \approx 7.389$, $e^1 \approx 2.718$ and $e^0 = 1$ [@derived]. Their sum is about $11.107$ [@derived].

Divide each by the sum: the probabilities are about $0.665$, $0.245$ and $0.090$ [@derived]. They add up to one, as they must [@derived].

Notice that a gap of one in score became a ratio of about $2.7$ in probability [@derived]. Softmax turns differences in score into ratios of probability.
:::

[[temperature|Temperature]] is a knob that changes this. Divide every score by a number $t$ before the softmax [@holtzman2020-nucleus]. With $t = 0.5$ the scores above become $4$, $2$ and $0$, and the probabilities become about $0.867$, $0.117$ and $0.016$ [@derived]. The favourite now dominates. With $t = 2$ they become $1$, $0.5$ and $0$, and the probabilities about $0.506$, $0.307$ and $0.186$ [@derived]. The choice is more spread out. Chapter 1 shows where this knob sits in a real system.

The same numbers measure how wrong a model is. If the correct next token was the first one, the model gave it probability $0.665$ [@derived]. Training uses minus the natural logarithm of that probability as the penalty: $-\ln 0.665 \approx 0.408$ [@derived]. Had the correct token been the third one, the penalty would be $-\ln 0.090 \approx 2.41$ [@derived]. This penalty is the [[cross-entropy|cross-entropy loss]]. It is small when the model was confident and right, and large when it was confident and wrong.

::: box confusion A probability from a model is not its confidence that something is true
**The wrong idea:** if a model gives a token probability 0.9, it is 90% sure the statement it is making is correct [@assume].

**What is actually going on:** the number is a probability over possible next pieces of text, learned from the statistics of training data and then reshaped by later training. A fluent false sentence can receive high probability, and a true but unusual phrasing can receive low probability. Whether these probabilities line up with how often the model is right is a separate, measurable property called calibration, and it varies between models and tasks. The chapter on evaluation returns to it.
:::

::: deeper engineer
**Softmax as a formula.** For scores $z_1, \dots, z_n$,

$$
p_i = \frac{e^{z_i / t}}{\sum_j e^{z_j / t}}
$$

**Why implementations subtract the maximum first.** The largest number FP32 can hold is about $3.40 \times 10^{38}$ [@kalamkar2019]. Since $\ln(3.40 \times 10^{38}) \approx 88.7$, any score above about $88.7$ makes $e^{z}$ overflow to infinity [@derived]. Subtracting the largest score from every score leaves the probabilities unchanged, because the common factor cancels between top and bottom, and keeps every exponent at zero or below. Every serious implementation does this.
:::

::: deeper code
```python cite=assume
import torch

logits = torch.tensor([2.0, 1.0, 0.0])
probs = torch.softmax(logits, dim=-1)        # tensor([0.6652, 0.2447, 0.0900])
loss = -torch.log(probs[0])                  # tensor(0.4076)
hot = torch.softmax(logits / 0.5, dim=-1)    # temperature 0.5
```

`torch.softmax` subtracts the maximum for you. Training code rarely calls softmax and log separately: it calls `torch.nn.functional.cross_entropy` on the raw logits, which fuses the two steps so that a probability that rounds to zero does not produce the logarithm of zero.
:::

## Slopes: derivatives and the chain rule

Training a model means nudging its weights so that the loss goes down. To know which way to nudge each weight, we need to know how the loss changes when that weight changes a little. That rate of change is a [[derivative]].

The derivative of a function at a point is its slope there. You can estimate it by moving the input a tiny step and seeing how much the output moves.

::: box calc A slope by hand
Let $f(x) = x^2$ and look at $x = 3$, where $f(3) = 9$ [@assume]. Step to $x = 3.001$: then $f(3.001) = 9.006001$ [@derived]. The output moved by $0.006001$ while the input moved by $0.001$, a ratio of about $6.001$ [@derived]. As the step shrinks the ratio approaches exactly $6$, which matches the rule that the slope of $x^2$ is $2x$ [@derived].
:::

A model is a long chain of functions: each layer takes the output of the one before. The [[chain-rule|chain rule]] says how slopes combine along a chain. The slope of the whole chain is the product of the slopes of its links.

::: box calc The chain rule by hand
Let $y = (2x + 1)^2$ and look at $x = 1$ [@assume]. Break it into two links: $u = 2x + 1$, then $y = u^2$ [@assume]. At $x = 1$, $u = 3$ [@derived].

The slope of $y$ with respect to $u$ is $2u = 6$ [@derived]. The slope of $u$ with respect to $x$ is $2$ [@derived]. The chain rule multiplies them: $6 \times 2 = 12$ [@derived].

Check by stepping: at $x = 1.001$, $u = 3.002$ and $y = 9.012004$, so $y$ rose by $0.012004$ for a step of $0.001$, a slope of about $12.004$ [@derived].
:::

A model has millions or billions of weights, and we want the slope of the loss with respect to each one. That collection of slopes is the [[gradient]]. It points in the direction in which the loss rises fastest, so training takes a small step the opposite way. Computing it efficiently, by applying the chain rule from the output backwards through every layer, is called [[backpropagation]]. The chapter on training builds it up step by step.

::: deeper engineer
**The backward pass costs about twice the forward pass.** For a layer $y = xW$, the chain rule gives two products: the gradient for the weights, $\partial L / \partial W = x^\top (\partial L / \partial y)$, and the gradient passed back to the layer before, $\partial L / \partial x = (\partial L / \partial y) W^\top$. Each is a matrix product of the same size as the forward one, so the backward pass needs about twice the FLOPs of the forward pass [@derived].

This is where a famous rule of thumb comes from. The GPT-3 paper counts 2 FLOPs per parameter per token forward and 4 backward, 6 in all [@brown2020-gpt3]. So training a dense model with $N$ parameters on $D$ tokens costs about $6ND$ FLOPs [@kaplan2020].
:::

## How computers store numbers

Everything so far assumed numbers are exact. Inside a chip they are not. A number is stored in a fixed number of bits, ones and zeros, and the choice of format decides how much memory a model needs, how fast it runs and how much electricity it uses. This is one of the most practical ideas in the whole atlas.

Most numbers in a model are stored in [[floating-point|floating point]], which is scientific notation in base two. A number like $6.02 \times 10^{23}$ has a sign, a set of significant digits and a power of ten [@assume]. A floating-point number has the same three parts: one sign bit, some [[exponent]] bits that choose a power of two, and some [[mantissa]] bits that hold the significant digits.

The split matters. Exponent bits decide the **range**: how large and how small a number can be. Mantissa bits decide the **precision**: how many significant digits survive.

| Format | Sign, exponent, mantissa bits | Largest normal value |
|---|---|---|
| FP32 | 1, 8, 23 | about $3.40 \times 10^{38}$ [@kalamkar2019] |
| FP16 | 1, 5, 10 | about $65{,}500$ [@kalamkar2019] |
| BF16 | 1, 8, 7 | about $3.38 \times 10^{38}$ [@kalamkar2019] |
| FP8 E5M2 | 1, 5, 2 | $57{,}344$ [@micikevicius2022-fp8] |
| FP8 E4M3 | 1, 4, 3 | $448$ [@micikevicius2022-fp8] |

Read the table slowly. [[bf16|BF16]] has the same eight exponent bits as FP32, so it covers the same range, but keeps only seven mantissa bits [@kalamkar2019]. FP16 makes the opposite trade: more precision than BF16, much less range [@kalamkar2019]. The two [[fp8|FP8]] formats push further still, and their names spell out their bits: E4M3 has four exponent and three mantissa bits [@micikevicius2022-fp8].

Try it. Type a number, or pick a preset, and watch what each format keeps.

{{explorer number-format}}

{{explorer number-format preset="tiny-gradient"}}

Why would anyone accept less precision? Because every bit costs memory, bandwidth and energy. A model with about 8 billion weights needs about 32 GB in FP32, 16 GB in BF16, 8 GB in FP8 and 4 GB in a four-bit format [@derived]. Halving the bits halves the bytes that must be stored, moved and read for every token. Chips also do low-precision arithmetic faster. NVIDIA's own specification for the H100 lists a peak of 3,958 teraFLOP/s for FP8, twice the 1,979 it lists for BF16, both figures with sparsity [@nvidia-h100-page]. The chapter on GPUs explains what "with sparsity" means and why real workloads reach a fraction of any peak.

The cost of fewer bits shows up in two ways. Numbers can fall outside the range: too large and they overflow, too small and they underflow to zero. And numbers that stay in range get rounded more coarsely. Training uses tricks for both. [[mixed-precision|Mixed precision]] training keeps a full-precision copy of the weights and does most arithmetic in half precision, which nearly halves memory requirements [@micikevicius2018-mixed]. For FP16, whose range is narrow, it also scales the loss up before computing gradients so that small gradients do not underflow [@micikevicius2018-mixed].

{{explorer number-format preset="big-activation"}}

Integers are a different trade again. An eight-bit integer has 256 possible values and a four-bit one has 16 [@derived]. To store weights in so few levels, [[quantisation]] picks a scale factor, divides each weight by it and rounds to the nearest level. Rounding error is large, but many trained models tolerate it for their weights, which is why four-bit versions of open models are common. How much accuracy is lost depends on the model, the method and the task, and the chapter on inference looks at real measurements.

{{explorer number-format preset="int4-weight"}}

::: box confusion BF16 is not a more precise FP16
**The wrong idea:** BF16 is a newer, better version of FP16.

**What is actually going on:** BF16 has fewer mantissa bits than FP16, seven against ten, so it is less precise [@kalamkar2019]. What it gains is range: its eight exponent bits match FP32 [@kalamkar2019]. For training, range matters more, because gradients span many orders of magnitude and FP16 needs loss scaling to keep small ones from vanishing [@wang2019-bf16].

**A second trap:** one paper describes BF16 as having "8 bits of mantissa" while another says seven [@kalamkar2019] [@wang2019-bf16]. Both are right. Normal floating-point numbers have an implicit leading one that is never stored [@micikevicius2018-mixed], so seven stored bits give eight bits of precision [@derived]. When sources disagree about bits, check whether they count that hidden bit.
:::

::: deeper engineer
**Reading the bits.** For a normal number, the value is $(-1)^{s} \times 2^{E - \text{bias}} \times 1.m$, where $E$ is the exponent field read as an unsigned integer and $1.m$ means a leading one followed by the mantissa bits as a binary fraction [@derived]. The leading one is implicit and never stored [@micikevicius2018-mixed]. Applying this rule reproduces every maximum in the table above, which is how this atlas tests its explorer [@derived]. The bias centres the exponent range: in FP8 it is 7 for E4M3 and 15 for E5M2 [@micikevicius2022-fp8]. An exponent field of all zeros marks subnormal numbers, which drop the hidden one to reach closer to zero at reduced precision.

**Digits of precision.** A format with $p$ bits of precision, counting the hidden bit, keeps about $p \log_{10} 2 \approx 0.301p$ decimal digits [@derived]. That gives about 7.2 digits for FP32, 3.3 for FP16 and 2.4 for BF16 [@derived].

**Why FP8 has two formats.** The FP8 paper recommends E4M3 for weights and activations and E5M2 for gradients, which need range more than precision [@micikevicius2022-fp8]. E4M3 also gives up infinities to stretch its largest value to 448 [@micikevicius2022-fp8]. In practice FP8 training also keeps a scale factor per tensor or per block, which this chapter's explorer leaves out.
:::

::: deeper code
```python cite=kalamkar2019
import torch

torch.finfo(torch.float16).max     # 65504.0
torch.finfo(torch.bfloat16).max    # about 3.39e38
torch.finfo(torch.bfloat16).eps    # 0.0078125, the gap above 1.0: 2 ** -7

model = model.to(torch.bfloat16)   # every weight now takes 2 bytes instead of 4
```

`model.to(torch.bfloat16)` is one line, but it changes what the model can represent. Training code usually does not convert the weights outright. It runs selected operations in low precision inside `torch.autocast`, keeps the master weights and optimiser state in FP32, and accumulates matrix products in FP32 inside the hardware even when the inputs are BF16. None of that is visible in the model definition.
:::

::: box history From FP32 to four bits
Neural networks were long trained in FP32. A 2017 paper, published at ICLR 2018, showed how to train in FP16 with an FP32 master copy of the weights and loss scaling [@micikevicius2018-mixed]. Google described BF16 on its TPU chips in 2019, choosing range over precision so that loss scaling was usually unnecessary [@wang2019-bf16]. In 2022, NVIDIA, Arm and Intel researchers proposed the two FP8 formats [@micikevicius2022-fp8]. Each step roughly halved the bytes per number.
:::

## A feel for scale

The numbers in this field are too big to picture, so we use powers of ten. Ten to the power twelve, written $10^{12}$, is a one followed by twelve zeros: a trillion [@derived]. Each step up the scale multiplies by ten. Names help: kilo means a thousand, mega a million, giga a billion, tera a trillion, peta a thousand trillion, and exa a million trillion.

The table in this explorer collects quantities from across the atlas. Each step to the right is ten times larger than the one before, so a small gap on the chart can hide a factor of a thousand.

{{explorer magnitude-ladder}}

Five kinds of quantity recur in every chapter: arithmetic counted in FLOPs, memory counted in bytes, power counted in watts, text counted in tokens and money counted in dollars. Learn to move between them and most claims about AI become checkable.

::: box calc Training GPT-3, by hand
GPT-3 has about 175 billion parameters and was trained on 300 billion tokens [@brown2020-gpt3]. Using the rule of six FLOPs per parameter per token, training costs $6 \times 175 \times 10^9 \times 300 \times 10^9 \approx 3.15 \times 10^{23}$ FLOPs [@derived]. The paper's own table gives $3.14 \times 10^{23}$ [@brown2020-gpt3]. The rule works.

How long is that? During Llama 3 training, each H100 GPU sustained about 400 teraFLOP/s, that is $4 \times 10^{14}$ FLOPs per second [@llama3-2024]. One such GPU would need $3.14 \times 10^{23} / 4 \times 10^{14} \approx 7.9 \times 10^8$ seconds, about 25 years [@derived]. Spread over 16,384 GPUs, the largest Llama 3 configuration, it would take about 13 hours [@derived].
:::

::: box calc Llama 3 405B: time, power and energy
Llama 3 405B was trained with $3.8 \times 10^{25}$ FLOPs on up to 16,384 H100 GPUs, each rated at 700 W [@llama3-2024].

At 400 teraFLOP/s per GPU, the arithmetic alone takes $3.8 \times 10^{25} / (16384 \times 4 \times 10^{14}) \approx 5.8 \times 10^6$ seconds, about 67 days [@derived].

The GPUs alone draw up to $16384 \times 700 \approx 11.5$ million watts, or 11.5 megawatts [@derived]. Over 67 days that is at most about $11.5 \times 67 \times 24 \approx 18{,}500$ megawatt hours [@derived].

What this leaves out: the servers' processors, the network, storage, cooling and power conversion all add to the GPUs' draw, while GPUs do not always run at their rated maximum. Failures and restarts add time, and the run was not at full size throughout [@llama3-2024]. Treat these as orders of magnitude, not measurements.
:::

::: box calc What a famous training cost counts
The DeepSeek-V3 report states that its final training run took 2.788 million H800 GPU hours and, at an assumed rental price of 2 dollars per GPU hour, cost 5.576 million dollars [@deepseek-v3-2024]. Check it: $2.788 \times 10^6 \times 2 = 5.576 \times 10^6$ [@derived].

The report itself says this covers only the official training run and excludes prior research and ablation experiments [@deepseek-v3-2024]. It also excludes buying the GPUs, building the cluster and paying the staff. A case study later in the atlas follows the debate this number started.
:::

Words convert to tokens too. A common rule of thumb for English text is that 100 tokens are about 75 words [@openai-tokens-help]. Llama 3 405B was trained on 15.6 trillion tokens [@llama3-2024]. By that rule it would be about 11.7 trillion words, though Llama 3 uses its own tokenizer and much of its data is not English, so treat the conversion as a rough guide [@derived].

::: box confusion FLOPs and FLOP/s are different units
**The wrong idea:** a chip with "1,000 teraFLOPS" can train a model that needs 1,000 tera FLOPs in a second [@assume].

**What is actually going on:** FLOPs (plural of FLOP) count an amount of work. FLOP/s count work per second, a rate. Marketing often writes both as "FLOPS". Divide the work by the rate to get a time, and then remember that the rate quoted is usually a peak that real workloads do not reach. Llama 3 training sustained 38% to 43% of the H100's peak BF16 rate on its model arithmetic [@llama3-2024].
:::

::: box why Why these orders of magnitude matter
Almost every question about AI's future is a question about these numbers. Can a model this large fit on one chip? That's bytes. How long will training take? That's FLOPs divided by FLOP/s. Can the grid supply a new datacentre? That's watts. Is a reported cost plausible? That's GPU hours times a price. With the five units and powers of ten you can check many headlines in a few lines of arithmetic.
:::

::: box connects Where this goes next
- Vectors, matrices and the dot product become [[attention]] in the chapter on the transformer.
- Derivatives and the chain rule become [[backpropagation]] in the chapter on training.
- Number formats return in the chapters on GPUs, distributed training and inference, where bytes per number decide what fits and how fast it runs.
- The $6ND$ rule is the starting point of the chapter on scaling laws [@kaplan2020].
:::

## What ages fastest

The mathematics in this chapter does not change. The examples do. Hardware specifications, the formats chips support and the size of the models used as examples are all snapshots {as of 2026-12}. New chips support new formats, four-bit and smaller formats are spreading, and every frontier model of a given year looks small a few years later. When you meet a number in this atlas with a date beside it, read the date first.
