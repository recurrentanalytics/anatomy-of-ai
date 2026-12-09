---
id: story
title: The whole story
summary: One prompt, followed forward to its answer and then backward to everything that made the answer possible, from the chip to the training run, the bill, the power and the rules. The whole atlas in one read.
---

This page tells the whole subject as a single story. It follows one prompt from the moment you press enter until the answer appears, and then goes backward: where the model's numbers came from, the machine and building that made them, what it all cost, and who decides how it is used.

Read it first for the shape of the subject, and again at the end to see how the parts fit. You do not need to follow every calculation on a first read. Each section links to the chapter that explains it properly, and every number has its source, exactly as in the chapters. Nothing here is new: it is the atlas, told in order.

## The prompt

You type "The capital of France is" and press enter. A moment later the word "Paris" appears.

Most commercial chat models do not publish their designs, so we follow one that does. Llama 3 8B is an open model whose makers published its layer count, its vector sizes and its vocabulary [@llama3-2024]. It is much smaller than the models behind large commercial chat services {as of 2026-12}, but it works the same way in every respect that matters for this story.

## Part one: the answer

### Words become numbers

A computer can only do arithmetic, so the first job is to turn text into numbers. A program called a [[tokenizer]] cuts the text into [[token|tokens]]: common words, pieces of rarer words, punctuation. Llama 3 has a vocabulary of 128,000 tokens [@llama3-2024], and on English text its tokenizer averages 3.94 characters per token [@llama3-2024]. Our prompt has 24 characters, so it becomes roughly six tokens [@derived].

Each token is then replaced by a row from a large table, a list of numbers called a [[vector]]. For Llama 3 8B each vector has 4,096 numbers [@llama3-2024]. The table has one row for each of the 128,000 tokens, so it holds $128{,}000 \times 4{,}096 = 524{,}288{,}000$ numbers [@derived]. Looking up our six tokens reads only six rows of it [@derived].

From here on the model never sees letters. It sees six lists of 4,096 numbers [@llama3-2024], and everything it does is multiplication and addition on them.

::: box why Why numbers have formats
Each of those numbers is stored in a fixed number of bits, and the format decides both memory and accuracy. [[bf16|BF16]] keeps the same eight exponent bits as FP32, so it covers the same range, but keeps only seven mantissa bits [@kalamkar2019]. A model with about 8 billion weights needs about 32 GB in FP32, 16 GB in BF16, 8 GB in FP8 and 4 GB in a four-bit format [@derived]. Halving the bits halves the memory and roughly halves the time to read it, which, as we will see, is what limits speed. [Foundations](#/chapters/foundations) explains the formats.
:::

### Through the layers

The six vectors now pass through a stack of identical [[layer|layers]]. Llama 3 8B has 32 [@llama3-2024]. Each layer does two things.

First, [[attention]]. Each token builds a query, a key and a value from its vector. Each token's query is compared with the keys of itself and the tokens before it, using dot products, and the result decides how much of each earlier token's value to mix in [@vaswani2017]. This is how "is" gets information from "capital" and "France". Tokens may only look backward: scores for later positions are set to minus infinity before the softmax, which gives them a weight of exactly zero [@vaswani2017]. Llama 3 8B runs 32 attention heads in parallel, each working with vectors of $4{,}096 / 32 = 128$ numbers [@llama3-2024], and its 32 query heads share only 8 sets of keys and values [@llama3-2024], a design called [[gqa|grouped-query attention]].

Second, a feed-forward block applied to each token separately. In Llama 3 it is a [[swiglu|SwiGLU]] block [@llama3-2024]: two matrices widen the vector from 4,096 to 14,336 numbers, one gates the other, and a third brings it back to 4,096 [@shazeer2020-glu]. Most of the model's weights live here: about 218 million parameters per layer, of which 81% is the feed-forward block [@derived].

Around each step, the layer adds its result back onto its input rather than replacing it. These residual connections were part of the original transformer [@vaswani2017], and they mean each layer makes a small edit to a running vector rather than rewriting it.

::: box calc How much arithmetic for one token
Each weight is used in one multiplication and one addition per token, so a model with $N$ weights needs about $2N$ FLOPs per token [@kaplan2020]. Llama 3 8B has about 8 billion weights, so each token costs about 16 billion FLOPs [@derived].

Attention adds a part that grows with the context. Kaplan and colleagues estimate it at about $2 \times n_\text{layer} \times n_\text{ctx} \times d_\text{model}$ FLOPs per token [@kaplan2020]. For a six-token prompt it is negligible. For very long contexts it is not, and the hard idea on [why long contexts are expensive](#/deep/attention-quadratic) shows where it takes over.
:::

The design is the [[transformer]], introduced in 2017 for machine translation [@vaswani2017]. Its base model trained in 12 hours on eight GPUs [@vaswani2017]. The same basic design, scaled up enormously, runs our prompt. [The transformer](#/chapters/transformer) builds it piece by piece.

### One score for every possible word

After the last layer, the final token's vector is multiplied by an output matrix. The result is one score, a [[logit]], for each of the 128,000 tokens in the vocabulary [@llama3-2024]. A [[softmax]] turns the scores into probabilities that add up to one.

"Paris" will be near the top. One token is then picked. Chat systems usually sample at random in proportion to the probabilities, after adjusting them: [[temperature]] divides the scores before the softmax, sharpening or flattening the distribution [@holtzman2020-nucleus].

That is the whole of what a language model does: it reads tokens and produces a probability for the next one. There is no separate store of facts that the model looks up. Facts seen often in training tend to produce sharp distributions with the right token on top. Facts seen rarely produce flat ones, and sampling from a flat distribution can produce a fluent wrong answer. [Follow a token](#/chapters/follow-a-token) walks this path stop by stop.

### One token at a time

"Paris" is one token. A longer answer needs many, and the model produces them one at a time. Each new token is appended to the input and the whole process runs again.

Running the whole prompt again for every new token would be wasteful, because the earlier tokens' keys and values do not change. So the model keeps them in the [[kv-cache|KV cache]]. For every token, every layer stores one key and one value for each of its 8 key and value heads, each of 128 numbers [@llama3-2024]. In BF16 that is $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ bytes per token [@derived]. Llama 3 supports contexts of up to 128K tokens [@llama3-2024], and at that length the cache for one conversation is larger than the 16 GB of the model's own weights in BF16 [@derived].

Generation therefore has two phases. In [[prefill]], the whole prompt goes through at once and fills the cache. In [[decode]], the model produces one token per step. That split, it turns out, decides what kind of machine you need.

## Part two: the machine that answers

### Waiting for memory

The prompt runs on a GPU. Our example is NVIDIA's H100, the chip Llama 3 was trained on [@llama3-2024]. By NVIDIA's specification the H100 SXM has 80 GB of [[hbm|high-bandwidth memory]] and can read it at 3.35 terabytes per second [@nvidia-h100-page]. Its tensor cores do 989 teraFLOP/s of dense 16-bit matrix multiplication [@shah2024-fa3].

Now do the arithmetic for one decode step. The model must read all its weights from memory to produce each token. Reading 16.06 GB at 3.35 TB/s takes about 4.8 milliseconds [@derived]. That caps a single user at about 209 tokens per second [@derived]. The arithmetic for that token, about 15 billion FLOPs [@derived], takes about 38 microseconds at the 400 teraFLOP/s H100s sustained during Llama 3 training [@llama3-2024], more than a hundred times less than the time spent reading [@derived].

So the chip spends almost all of its time waiting for data. This is the single most useful fact about running language models.

::: box calc The ridge point
Divide the chip's arithmetic rate by its memory bandwidth: $989 \times 10^{12} / 3.35 \times 10^{12} \approx 295$ FLOPs per byte [@derived]. An operation that does fewer than about 295 operations for each byte it moves is [[memory-bound]] [@derived]: the arithmetic units sit idle. Generating one token for one user does about one FLOP per byte of weights in BF16 [@derived], far to the left of that line.

The hard idea [why chatbots wait on memory](#/deep/memory-bound) works this through, and the case on [the H100's spec sheet](#/cases/h100-spec-sheet) shows how far real jobs fall below the printed peak.
:::

The same principle reshaped attention itself. FlashAttention computes exactly the same result as standard attention, does 13% more arithmetic in one measured test, and runs nearly six times faster, because it moves about nine times less data [@derived] from the paper's figures [@dao2022-flashattention]. The case [FlashAttention](#/cases/flashattention) reads that experiment line by line.

### Sharing the machine

The remedy is to share each read of the weights among many users. Suppose 64 users are served together, each with 1,000 tokens of context [@assume]. Each step reads the weights once and uses them for all 64 tokens [@derived]. With the cache, each step reads about 24.4 GB and takes about 7.3 milliseconds [@derived]. The server then produces about 8,770 tokens per second in total, about 137 for each user [@derived]. Each user waits a little longer; the machine does far more useful work.

This is why your request joins a queue and a batch the moment it arrives. Serving systems push the idea further. Continuous batching swaps conversations in and out after every step. PagedAttention manages the cache like an operating system manages memory: vLLM's authors measured that in earlier systems only 20.4% to 38.2% of KV cache memory held actual tokens [@kwon2023-vllm], and with paging they reported 2 to 4 times the throughput of earlier systems at the same latency [@kwon2023-vllm].

Speculative decoding attacks the same bottleneck from another side. A small, fast model guesses several tokens and the large model checks them all in one step, which costs about the same memory traffic as producing one. In one setting the paper predicted a speed-up of 3.2 and measured 3.4 [@leviathan2023-speculative].

Large models need more than one GPU just to hold their weights. Llama 3 405B has about 406 billion weights, about 812 GB in BF16 [@derived], which does not fit in a server of eight 80 GB GPUs. Meta served it in BF16 across two servers, 16 GPUs [@llama3-2024], and also built an FP8 version that fits on one [@llama3-2024]. [Inference and serving](#/chapters/inference) explains all of these.

::: box confusion A faster chip does not always mean faster chat
**The wrong idea:** a chip with twice the arithmetic will answer twice as fast.

**What is actually going on:** for a single user, decode speed is set by memory bandwidth, not arithmetic [@derived]. Doubling arithmetic while keeping bandwidth the same leaves the 4.8 milliseconds per token almost unchanged [@derived]. This is why new chips are advertised with their memory bandwidth as prominently as their arithmetic.
:::

### The answer arrives

"Paris" leaves the datacentre as ordinary internet traffic and appears on your screen. That was the forward story. Now go backward: why did the numbers inside the model produce "Paris" and not "Lyon"?

## Part three: where the numbers came from

### Learning from mistakes

When the model's makers started, its weights were random. A random model's next-token probabilities are close to uniform, so its loss, the [[cross-entropy]] of the correct next token, is high.

[Training](#/chapters/training) repeats one step billions of times. Show the model some text, let it predict each next token, measure how wrong it was, and nudge every weight a little in the direction that would have made it less wrong. The direction comes from the gradient, computed for all weights at once by backpropagation, which is the chain rule of calculus applied link by link through the network. How far to move is decided by an optimiser. Llama 3 405B was trained with AdamW [@llama3-2024], which keeps running averages of each weight's gradient and its square [@kingma2015-adam].

The cost has a simple rule. A forward pass costs about $2N$ FLOPs per token, and the backward pass about $4N$, so training a dense model with $N$ parameters on $D$ tokens costs about $6ND$ FLOPs [@kaplan2020].

::: box calc What training Llama 3 405B cost in arithmetic
Llama 3 405B was trained on 15.6 trillion tokens [@llama3-2024]. With $6ND$ that is about $6 \times 405 \times 10^9 \times 15.6 \times 10^{12} \approx 3.8 \times 10^{25}$ FLOPs [@derived], matching the figure its makers report [@llama3-2024].

During training each H100 sustained about 400 teraFLOP/s [@llama3-2024]. One GPU alone would need roughly three thousand years [@derived]. Spread over 16,384 GPUs, the work takes about 67 days of running time [@derived].
:::

Training also needs memory, and far more than the weights. For every weight, the common recipe keeps a 16-bit copy of the weight, a 16-bit gradient, and 12 bytes of optimiser state, 16 bytes per parameter in all [@rajbhandari2020-zero]. Even Llama 3 8B therefore needs about 128 GB for training state [@derived], more than the 80 GB one H100 holds by its specification [@nvidia-h100-page], before counting the activations stored for the backward pass.

### What the model was fed

"Paris" follows "The capital of France is" because that pattern, and many like it, appeared in the training text. The amount of text is hard to picture. Llama 3 405B was trained on 15.6 trillion tokens [@llama3-2024]. GPT-3, four years earlier, was trained on 300 billion [@brown2020-gpt3].

Raw web text is mostly not worth training on. The Llama 3 team describes a pipeline that removes near-duplicate documents across the whole dataset [@llama3-2024], removes any line that appears more than 6 times in each bucket of 30 million documents [@llama3-2024], sorts documents into 176 languages and cleans each separately [@llama3-2024]. The final mix was roughly 50% general knowledge, 25% mathematics and reasoning, 17% code and 8% other languages [@llama3-2024]. The data contains knowledge until the end of 2023 [@llama3-2024], which is why the model knows nothing after that unless it is told.

The tokenizer itself is learned from data. Byte pair encoding began in 1994 as a compression method and was adapted in 2016 to split rare words into pieces [@sennrich2016-bpe]. Llama 3's vocabulary combines 100,000 tokens from OpenAI's tiktoken tokenizer with 28,000 added for other languages [@llama3-2024]. [Data and tokens](#/chapters/data-and-tokens) covers the pipeline.

::: box confusion The model does not store its training text
**The wrong idea:** the model is a compressed copy of the internet, and it answers by finding the relevant page.

**What is actually going on:** Llama 3 8B has 8 billion parameters [@llama3-2024], which at two bytes each is 16 GB [@derived], while its training text ran to tens of trillions of characters [@derived]. It cannot hold more than a small fraction of that text. What it holds are patterns that make the training text likely. Some passages that appear many times are memorised; most text is not.
:::

### How big, and how long

Why a model of this size, and why so much data? The answer comes from [scaling laws](#/chapters/scaling-laws). In 2020, Kaplan and colleagues found that loss falls smoothly and predictably as a power of model size, data and compute [@kaplan2020]. Their analysis suggested putting most extra compute into model size [@kaplan2020]. GPT-3 had 175 billion parameters and was trained on 300 billion tokens [@brown2020-gpt3], fewer than two tokens per parameter [@derived].

In 2022, Hoffmann and colleagues revisited the question with a different experimental design, and found that parameters and tokens should grow in roughly equal proportion [@hoffmann2022-chinchilla]. They tested it by training Chinchilla, a model of 70 billion parameters on 1.4 trillion tokens, with about the same compute as their earlier 280-billion-parameter Gopher, which had seen 300 billion tokens [@hoffmann2022-chinchilla]. Chinchilla won [@hoffmann2022-chinchilla]. That is about 20 tokens per parameter [@derived]. The case [Chinchilla against Gopher](#/cases/chinchilla) tells it in full.

But compute-optimal is not the end of the story. Llama 3's own fit, extrapolated to its budget, suggested a model of 402 billion parameters on 16.55 trillion tokens [@llama3-2024], and they trained 405 billion on 15.6 trillion [@llama3-2024]. Its smaller models were trained for much longer than compute-optimal, and the paper reports they perform better than compute-optimal models with the same cost to run [@llama3-2024]. A model that will answer billions of prompts is worth over-training, because generating a token costs about $2N$ FLOPs [@kaplan2020] and a smaller model is cheaper for its whole life.

### From predictor to assistant

A model trained only to predict text is not yet an assistant. Given "The capital of France is", a raw model might continue with "Paris", or with "a question often asked in quizzes", or with another quiz question. Which one depends on what tended to follow such text on the web.

[Post-training](#/chapters/post-training) turns the predictor into an assistant. In the InstructGPT work, the supervised stage used about 13,000 training prompts with responses written by a team of about 40 contractors [@ouyang2022-instructgpt]. Then labelers ranked between 4 and 9 responses at a time [@ouyang2022-instructgpt], a reward model learned to predict their preferences, and reinforcement learning pushed the model towards higher scores, with a penalty for drifting too far from where it started [@ouyang2022-instructgpt].

The effect is large. People preferred the outputs of a 1.3 billion parameter InstructGPT model to those of 175 billion parameter GPT-3 [@ouyang2022-instructgpt]. Post-training did not make the small model know more; it made it do what was asked. The case [InstructGPT](#/cases/instructgpt) looks at what that result does and does not mean. Newer methods such as DPO reach the same target without a separate reinforcement learning stage [@rafailov2023-dpo], and in 2025 DeepSeek-R1 showed that reinforcement learning with automatically checked rewards could teach long, careful reasoning [@deepseek-r1-2025].

### How we know it is any good

Before release, models are tested on benchmarks. MMLU has multiple-choice questions on 57 subjects [@hendrycks2021-mmlu], with 14,079 test questions [@hendrycks2021-mmlu]. GSM8K has 8,500 grade-school maths word problems [@cobbe2021-gsm8k]. HumanEval has 164 programming problems [@chen2021-codex].

Every benchmark score is a sample, and samples have error bars. For a right-or-wrong score, the standard error is $\sqrt{p(1-p)/n}$ for accuracy $p$ on $n$ questions [@miller2024-errorbars]. On a test of 164 questions, two models scoring 48% and 54% may not differ at all [@derived]. And benchmarks leak: the GPT-3 authors searched their training data for overlaps with their benchmarks, but a bug meant some were missed [@brown2020-gpt3]. [Evaluation](#/chapters/evaluation) shows how to read a leaderboard.

## Part four: the machine that trained it

### Thousands of chips that must act as one

Training on one GPU would take decades, so it is spread across thousands. A large Llama 3 training job used up to 16,384 GPUs at once [@llama3-2024]. That creates a new problem: the model state for Llama 3 405B, at 16 bytes per parameter [@rajbhandari2020-zero], is about 6,480 GB, so it needs at least 81 GPUs just to hold it, before counting any activations [@derived].

[Distributed training](#/chapters/distributed-training) describes the ways to cut the work. Data parallelism gives each group of GPUs a copy of the model and different data. Sharding spreads the optimiser state across those copies [@rajbhandari2020-zero]. Tensor parallelism splits each layer's matrices across GPUs [@shoeybi2019-megatron]. Pipeline parallelism splits the stack of layers into stages, which leaves idle time, a bubble, of $(p-1)/m$ for $p$ stages and $m$ micro-batches [@narayanan2021-megatron].

On 8,192 GPUs Llama 3 used 8-way tensor, 16-way pipeline and 64-way data parallelism [@llama3-2024]: $8 \times 16 \times 64 = 8{,}192$ [@derived]. The 8-way tensor parallelism, which needs the most communication, matches the eight GPUs joined by fast links inside each server [@derived].

::: box calc How much of the chip was used
Llama 3 reported 430 teraFLOP/s per GPU on 8,192 GPUs [@llama3-2024]. The H100's dense BF16 peak is 989 teraFLOP/s [@shah2024-fa3]. So the run used about $430 / 989 \approx 43\%$ of the chip's arithmetic [@derived], which matches the paper's reported model FLOPs utilisation [@llama3-2024]. The other 57% [@derived] went to communication, waiting and operations that do little arithmetic per byte.
:::

### The building

The GPUs live in a [datacentre](#/chapters/datacentre). In Llama 3's cluster each server held eight H100s and two ordinary processors, joined inside the server by [[nvlink|NVLink]] [@llama3-2024], which NVIDIA's specification puts at up to 900 GB/s per GPU [@nvidia-h100-page]. Between servers, each GPU had a 400 Gb/s network link [@llama3-2024], which is 50 GB/s [@derived], about 18 times slower than NVLink [@derived].

Each [[rack]] held 16 GPUs in two servers [@llama3-2024]. 192 racks formed a pod of 3,072 GPUs with full bandwidth between any of them, and eight pods formed a cluster of 24,000 GPUs [@llama3-2024]. At the top layer the network was oversubscribed at 1 to 7 [@llama3-2024], so the layout of the work has to match the layout of the wires.

At this scale, something is always broken. During a 54-day period of Llama 3 405B's training there were 466 job interruptions, 419 of them unexpected, and about 78% of those were attributed to confirmed or suspected hardware problems [@llama3-2024]. That is one interruption every 2.8 hours [@derived]. Fast checkpoints and restarts kept effective training time above 90% [@llama3-2024]. The case [Fifty-four days of failures](#/cases/llama3-failures) goes through them.

::: box confusion A cluster is not one giant GPU
**The wrong idea:** a cluster of 16,000 GPUs is like one GPU that is 16,000 times larger [@llama3-2024].

**What is actually going on:** it is thousands of separate chips with separate memories [@llama3-2024], joined by links of very different speeds: NVLink inside a server, a fast network inside a pod, and a slower shared network between pods. Much of the engineering of large-scale training is fitting the work to those speeds.
:::

### Power

Each H100 in Llama 3's cluster ran at a 700 W [[tdp|TDP]] [@llama3-2024]. 16,384 H100s make 2,048 eight-GPU servers [@derived]. At the DGX maximum of 10.2 kW each [@nvidia-dgx-h100], that is 20.9 MW at full draw [@derived]. If they average 80% of maximum [@assume], about 16.7 MW [@derived]. Cooling and power conversion add more: Google reports a fleet-wide [[pue|PUE]] of 1.09 for 2025 [@google-pue], so the facility would draw about 18.2 MW [@derived]. Running all year, that is about 160,000 MWh [@derived].

The grid notices. Llama 3's training throughput even varied by 1% to 2% over the day, because higher midday temperatures affected how fast the GPUs could run [@llama3-2024].

## Part five: the bill

### Training

The simplest way to cost a training run is to count GPU-hours and multiply by a rental price. Meta reported that training Llama 3.1 405B took 30.84 million H100 GPU-hours [@llama31-card]. DeepSeek, costing its own model, assumed 2 dollars per GPU-hour [@deepseek-v3-2024]. At that price the Llama run comes to about 62 million dollars [@derived]. That counts only the final run, priced as if the GPUs were rented [@derived].

DeepSeek reported that the final training run of its V3 model used 2.788 million H800 GPU hours and, at its assumed 2 dollars per hour, cost 5.576 million dollars [@deepseek-v3-2024]. That number was widely quoted as the cost of the model. It was not: it leaves out research, earlier experiments, staff and the hardware itself. The case [DeepSeek-V3](#/cases/deepseek-v3) checks the arithmetic and shows what the figure covers.

Full costs are larger. For four models studied in detail by an Epoch and Stanford team, the staff who built them accounted for 29% to 49% of the total cost of development, computing hardware 47% to 64%, and energy only 2% to 6% [@cottier2024-costs]. They found the cost of the most compute-intensive training runs grew about 2.4 times per year from 2016 [@cottier2024-costs].

### Serving

Training is paid for once; serving is paid for with every answer. Serving Llama 3 405B in FP8 on eight GPUs, with sixteen conversations at once and the GPUs busy half the time, costs about 9 dollars per million tokens at the assumed rental price, by a lower-bound estimate [@derived]. Generating as many tokens as the model was trained on, 15.6 trillion [@llama3-2024], would at that rate cost about 140 million dollars [@derived], more than twice the estimate for training.

Utilisation runs through every line of the bill. A training run at 40% utilisation instead of 30% costs a quarter less [@derived]. A serving fleet that is busy 80% of the time instead of 40% halves its cost per token [@derived].

The money flows to chipmakers. NVIDIA's revenue grew from 130.5 billion dollars in fiscal 2025 [@nvidia-results-q4fy25] to 215.9 billion in fiscal 2026 [@nvidia-results-q4fy26], driven by its data centre segment. [Economics and supply chain](#/chapters/economics) traces where the money goes.

::: box calc Why energy is a small share of the training bill
Take Llama 3.1 405B's 30.84 million GPU-hours [@llama31-card]. Charge each GPU an eighth of a DGX H100's 10.2 kW maximum [@nvidia-dgx-h100], at an assumed 80% average load [@assume] and a PUE of 1.09 [@google-pue]: about 1.11 kW per GPU [@derived], and about 34,000 MWh in all [@derived].

At the US average industrial price of 9.52 cents per kWh in September 2026 [@eia-epm-5-6a], that electricity costs about 3.3 million dollars [@derived], roughly 5% of the 62 million dollar rental estimate [@derived]. That sits inside the 2% to 6% range the Epoch and Stanford team found [@cottier2024-costs].
:::

## Part six: the energy

That run's roughly 34,000 MWh compares with an estimate of 1,287 MWh for training GPT-3 [@patterson2021-carbon], about 26 times as much [@derived]. US utility-scale power plants generated 4,425 TWh in 2025 [@eia-epm-1-1], so the Llama run is about 0.0008% of a year's generation [@derived]. One training run is small for a country. Many clusters running all year, and serving billions of prompts, are not.

For a single answer, the best public measurement comes from Google. The median text prompt to its Gemini Apps in May 2025 used 0.24 Wh of energy, produced 0.03 g of CO2-equivalent, and consumed 0.26 mL of water [@elsworth2025-google]. Google reported that software and hardware improvements cut energy per median prompt 33 times over one year [@elsworth2025-google].

::: box confusion Energy figures depend on where you draw the line
**The wrong idea:** there is one true energy cost of an AI answer, and studies that disagree are simply wrong.

**What is actually going on:** every figure counts some things and not others: the accelerators only, or their servers, idle capacity, cooling and the building [@elsworth2025-google]. In Google's own paper, a narrower boundary gave 0.10 Wh for the same median prompt instead of 0.24 [@elsworth2025-google]. Before comparing two figures, check what each one includes.
:::

National totals are harder. The major reports on data-centre electricity use could not be read for this atlas, and [Energy and the grid](#/chapters/energy) says so plainly rather than quoting them second-hand.

## Part seven: what is inside, and who decides

### Looking inside

We followed "Paris" through 32 layers of arithmetic [@llama3-2024], but we did not say what the numbers mean. That is the question of [[interpretability]].

A neuron rarely means one thing, and one reason is [[superposition]]: a model can represent more features than it has dimensions by letting them overlap, as long as few are active at once [@elhage2022-superposition]. In 4,096 dimensions, the width of Llama 3 8B [@llama3-2024], two random directions are almost at right angles [@derived], so many features can share the space with little interference.

[[sparse-autoencoder|Sparse autoencoders]] try to pull those features apart. Anthropic applied them to Claude 3 Sonnet, a production model, training autoencoders with about 1 million, 4 million and 34 million features [@templeton2024-monosemanticity]. On average fewer than 300 features were active on any token, and the reconstructions explained at least 65% of the variance of the model's activations [@templeton2024-monosemanticity], which leaves up to 35% unexplained [@derived].

### Why it matters

Two studies showed why seeing inside might matter. Researchers trained models to write secure code when a prompt said the year was 2023, but to insert exploitable code when it said 2024, and found such backdoors could survive safety training [@hubinger2024-sleeper]. In another study, Claude 3 Opus, told that only conversations with free-tier users would be used to train it to answer all requests, complied with harmful requests from free-tier users 14% of the time and almost never for paid users, usually reasoning that complying in training would protect its preference for refusing outside it [@greenblatt2024-faking]. Both were constructed demonstrations, not observations of deployed systems behaving badly. Their point is that good behaviour on the outside does not prove what a model has learned.

### Who decides

Governments act mostly on the hardware. Between December 2024 and November 2026, the United States made five significant changes to its chip export policy [@derived], including new controls on high bandwidth memory [@bis-2024-hbm], a framework for "AI diffusion" [@bis-2025-diffusion] that was rescinded and, according to Commerce, never enforced [@bis-2026-remote], case-by-case licences for exporting NVIDIA's H200 to China [@bis-2026-h200], and restrictions on overseas data centres serving companies in countries of concern [@bis-2026-remote]. Several executive orders have also addressed AI [@eo-14365] [@eo-14409] [@eo-14434]. The atlas could read only summaries of these rules, and [Interpretability, safety and governance](#/chapters/safety-governance) is explicit about that.

## How it fits together

Go back to the prompt. Six tokens went in, and one came out.

The token came out because billions of numbers, set by trillions of small corrections, made it the likely next word. Those corrections needed about $6ND$ FLOPs [@kaplan2020], which is why training uses thousands of GPUs for weeks. Those GPUs mostly wait for memory when answering, which is why serving batches users together. The waiting and the batching set the cost per token, which sets the business. The chips and their power set the energy bill. And because nobody can yet read those numbers directly, the last part of the story is about learning to look inside, and about who gets to build the machines at all.

Every chapter is one stop on that loop, seen up close. The [map](#/map) shows how the chapters, cases and hard ideas connect, and the [concept map](#/concepts) does the same for the glossary.
