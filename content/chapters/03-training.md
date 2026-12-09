---
id: training
title: Training
number: 3
part: model
asOf: 2026-12
summary: How a network's weights are found. Loss, gradient descent, backpropagation and the optimisers and schedules that make it work for billions of parameters, with the memory bill at the end.
---

A network with random weights computes nonsense. Training turns it into something useful by adjusting its weights, a tiny step at a time, in whatever direction makes its mistakes smaller. This chapter builds that process from parts you already have: the [[loss]] from the softmax section of the foundations chapter, the [[gradient]] from the section on slopes, and the network from the previous chapter.

## The loop

Every training run, from the tiny network in the last chapter to a large language model, repeats one loop:

1. Take a batch of examples from the training data.
2. Run them through the network: the **forward pass**.
3. Measure how wrong the outputs are with a single number, the loss.
4. Work out, for every weight, how the loss would change if that weight changed a little: the **backward pass**.
5. Nudge every weight a little in the direction that lowers the loss: the **update**.

For a language model, an example is a stretch of text, and the task at every position is to predict the next token. The loss is the [[cross-entropy|cross-entropy]]: minus the logarithm of the probability the model gave to the token that actually came next, averaged over every position in the batch. No one labels the data. The text supplies its own answers, which is why language models can learn from so much of it.

## Walking downhill

Picture the loss as a landscape. Each possible setting of the weights is a location, and the height there is the loss. Training is a walk downhill. The gradient points uphill, in the steepest direction, so each step goes the opposite way:

$$
w \leftarrow w - \eta \, \frac{\partial L}{\partial w}
$$

The number $\eta$ is the **learning rate**. It sets the step size, and it is the most important dial in training.

::: box calc Gradient descent by hand
Let the loss be $L = w^2$, a bowl with its bottom at $w = 0$ [@assume]. The gradient is $2w$, so each step does $w \leftarrow w - \eta \times 2w = (1 - 2\eta) w$ [@derived].

With $\eta = 0.1$, each step multiplies $w$ by $0.8$ [@derived]. Starting from $w = 1$, after 40 steps $w = 0.8^{40} \approx 0.00013$ [@derived]. Steady progress.

With $\eta = 1.05$, each step multiplies $w$ by $-1.1$ [@derived]. The weight flips sign and grows every step: training diverges. Any learning rate above one does this on this bowl [@derived].

With $\eta = 0.005$, each step multiplies by $0.99$, and after 40 steps $w$ is still about $0.67$ [@derived]. Safe, and slow.
:::

{{explorer descent}}

{{explorer descent preset="too-big"}}

A real loss landscape has as many dimensions as the model has weights, billions of them. It cannot be pictured. But the two-dimensional pictures capture the behaviours that matter: steps too large overshoot, steps too small stall, and narrow valleys make plain descent zigzag.

{{explorer descent preset="zigzag"}}

### Batches and noise

The true loss is an average over all the training data. Computing its gradient exactly would mean processing all of it before every step. Instead, each step uses a random batch, and the gradient of the batch loss is a noisy estimate of the true one. This is **stochastic gradient descent**. The noise is not only a cost: it lets training move through flat regions and saddles where an exact gradient might stall.

Batches for language models are large and are counted in tokens. Llama 3 405B started with batches of 4 million tokens and doubled them twice, to 16 million [@llama3-2024].

## Backpropagation

The update needs the gradient of the loss with respect to every weight. For billions of weights, it must be computed efficiently. [[backpropagation|Backpropagation]] does it by applying the [[chain-rule|chain rule]] backwards through the network, reusing every intermediate result.

The idea fits in one tiny example. The model has one weight and one bias and predicts $wx + b$; the loss is the squared error. Step through it below, forward then backward.

{{explorer backprop}}

::: box calc Backpropagation by hand
Take input $x = 2$, weight $w = 0.5$, bias $b = 1$ and target $y = 3$ [@assume].

**Forward.** $m = wx = 1$, then $z = m + b = 2$, then $d = z - y = -1$, then $L = d^2 = 1$ [@derived].

**Backward.** Start from $\partial L / \partial d = 2d = -2$ [@derived]. Subtraction passes the gradient through unchanged, so $\partial L / \partial z = -2$ [@derived]. Addition passes it to both its inputs: $\partial L / \partial b = -2$ and $\partial L / \partial m = -2$ [@derived]. Multiplication passes to each input the gradient times the other input: $\partial L / \partial w = -2 \times 2 = -4$ and $\partial L / \partial x = -2 \times 0.5 = -1$ [@derived].

**Update** with $\eta = 0.1$: $w \leftarrow 0.5 + 0.4 = 0.9$ and $b \leftarrow 1 + 0.2 = 1.2$ [@derived]. Now $wx + b = 3$, exactly the target [@derived]. One step rarely lands so neatly; the numbers were chosen so it would.
:::

Every node needed only its own local rule: what its slope is with respect to each input. A network with billions of weights is the same, with matrices in place of single numbers. The backward pass visits each operation once, in reverse, and does about twice the arithmetic of the forward pass [@brown2020-gpt3].

::: deeper engineer
**Why reverse order is cheap.** The loss is one number and the weights are many. Going backward, each operation receives one gradient for its output and produces gradients for its inputs, so the whole gradient costs a small constant multiple of the forward pass. Going forward, you would need one pass per weight. This is reverse-mode automatic differentiation, and every deep learning framework is built around it.

**Where six FLOPs per token comes from.** The forward pass costs about $2N$ FLOPs per token for $N$ parameters; the backward pass needs gradients for both weights and inputs, each about $2N$; together about $6N$ [@brown2020-gpt3]. So training on $D$ tokens costs about $6ND$ [@kaplan2020]. Check it against Llama 3 405B: $6 \times 405 \times 10^9 \times 15.6 \times 10^{12} \approx 3.8 \times 10^{25}$ FLOPs [@derived], matching the figure its makers report [@llama3-2024].

**What must be kept for the backward pass.** Multiplication needs the value of its other input to compute its gradient, as the box showed. So the forward pass must store intermediate values, called activations, until the backward pass uses them. This is the largest variable part of training memory.
:::

## Better than plain descent: optimisers

Plain gradient descent uses one learning rate for every weight. That fails when some directions are steep and others shallow, as in the narrow valley. Two ideas fix most of it.

**Momentum** keeps a running average of recent gradients and steps along that. Bounces across a valley cancel out, while steady progress along it accumulates.

{{explorer descent preset="momentum"}}

**Adam** also keeps a running average of each gradient's square, and divides each step by its square root [@kingma2015-adam]. Directions with consistently large gradients get smaller steps and directions with small gradients get larger ones, so every weight moves at a sensible pace. Its published defaults are a learning rate of $0.001$ and averaging factors of $0.9$ and $0.999$ [@kingma2015-adam].

{{explorer descent preset="adam"}}

Most language models are trained with AdamW, a variant that applies weight decay, a steady pull of every weight towards zero, separately from the gradient step [@loshchilov2019-adamw]. Llama 3 405B was trained with it [@llama3-2024].

::: deeper engineer
**Adam in full** [@kingma2015-adam]. For each weight, with gradient $g_t$ at step $t$:

$$
% [@kingma2015-adam]
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$

$$
% [@kingma2015-adam]
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}, \qquad w_t = w_{t-1} - \eta \, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

The corrections in the middle compensate for starting the averages at zero. Note what the update depends on: the ratio of the average gradient to its typical size, so its magnitude is roughly $\eta$ whatever the scale of the gradients. That is why Adam's learning rate transfers across problems better than plain descent's.

**The memory cost.** $m$ and $v$ are two extra numbers for every weight. With a full-precision master copy of the weights, that is where most of training's memory goes, as the last section shows.
:::

### Schedules

The best learning rate changes during training. At the start, the weights are random and large steps are dangerous, so training ramps the rate up over the first steps, a **warm-up**. Later, small steps settle the model into a good region, so the rate decays. Llama 3 405B used a peak learning rate of $8 \times 10^{-5}$, a linear warm-up of 8,000 steps, and a cosine decay to $8 \times 10^{-7}$ over 1,200,000 steps [@llama3-2024].

::: box confusion A lower loss is not the same as a smarter model
**The wrong idea:** training lowers the loss, so whatever lowers the loss further makes the model better.

**What is actually going on:** the loss measures how well the model predicts its training distribution. A model can lower its training loss by memorising examples, which does not help on new text. That is why runs track loss on held-out data the model never trains on. Even held-out loss is only a proxy: two models with similar loss can differ in the skills people care about. The chapters on scaling laws and evaluation show how far the proxy can be trusted.
:::

::: box confusion The learning rate is not how fast the model learns facts
**The wrong idea:** a higher learning rate means the model learns more per example, so turning it up speeds training.

**What is actually going on:** the learning rate scales the size of each weight update. Too high and training becomes unstable or diverges, as the explorer shows; too low and progress stalls. The useful range is narrow and found by experiment, often on smaller models first. It is a stability dial, not a knowledge dial.
:::

## The memory bill

Training needs far more memory than the finished model. For every weight, the most common recipe keeps a 16-bit copy of the weight, a 16-bit gradient, and 12 bytes of optimiser state: a 32-bit master copy of the weight plus Adam's two averages [@rajbhandari2020-zero]. That is 16 bytes per parameter [@rajbhandari2020-zero].

::: box calc Training memory for Llama 3 8B
At 16 bytes per parameter, 8.03 billion parameters need about 128 GB for weights, gradients and optimiser state [@derived]. One H100 has 80 GB by its specification [@nvidia-h100-page]. The model does not fit for training on one GPU, before storing a single activation [@derived].

Activations add more. Korthikanti and colleagues estimate the activations of one transformer layer at $sbh(34 + 5as/h)$ bytes, for sequence length $s$, sequences per batch $b$, vector size $h$ and $a$ attention heads [@korthikanti2022]. For Llama 3 8B with $s = 4096$, $b = 1$, $h = 4096$ and $a = 32$, that is about $16.8$ million times $194$, or $3.3$ GB per layer, and about $104$ GB for 32 layers [@derived]. The formula was derived for a slightly different layer design, so treat this as an estimate.

Storing only each layer's input and recomputing the rest during the backward pass cuts activations to $2sbh$ bytes per layer [@korthikanti2022], about $1.1$ GB for all 32 layers [@derived]. The price is an extra forward pass, which can cost 30 to 40% more computation time [@korthikanti2022].
:::

{{explorer memory}}

{{explorer memory preset="train-405b"}}

This is why training large models is always a distributed problem. The memory must be split across many GPUs, which the chapter on [distributed training](#/chapters/distributed-training) explains. ZeRO, the paper this accounting comes from, is one of the main ways of splitting it [@rajbhandari2020-zero].

::: deeper code
A training step in PyTorch:

```python cite=llama3-2024
opt = torch.optim.AdamW(model.parameters(), lr=8e-5, betas=(0.9, 0.95), weight_decay=0.1)

for tokens in loader:                      # a batch of token ids
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(tokens[:, :-1])     # predict each next token
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    loss.backward()                        # fills p.grad for every parameter
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()                             # the AdamW update
    opt.zero_grad()
    scheduler.step()                       # warm-up, then cosine decay
```

The learning rate matches the peak reported for Llama 3 405B [@llama3-2024]. The other settings, the averaging factors, the weight decay and the clipping threshold, are common choices shown for illustration, not values from that paper [@assume].

Eight lines, and they hide almost everything that makes large-scale training hard: how the batch, the model and the optimiser state are split across thousands of GPUs, how gradients are averaged between them, how checkpoints are saved, and what happens when one of the GPUs fails, which at scale happens often [@llama3-2024].
:::

::: box history A short history of the optimiser
Backpropagation was known and used for decades before deep learning took off; the obstacles were data, compute and tricks like good initialisation. Adam was published at ICLR 2015 [@kingma2015-adam] and became the default for most deep learning. AdamW, which fixes how Adam handles weight decay, followed at ICLR 2019 [@loshchilov2019-adamw]. Most large language models described in published papers are trained with AdamW or close variants {as of 2026-12}.
:::

::: box connects Where this goes next
- The [scaling laws](#/chapters/scaling-laws) chapter asks how loss falls as models and data grow, using the rule of six FLOPs per parameter per token from this chapter [@kaplan2020].
- The [distributed training](#/chapters/distributed-training) chapter splits the memory bill across thousands of GPUs.
- The [post-training](#/chapters/post-training) chapter applies the same loop with different data and different losses.
:::

## What ages fastest

The loop, backpropagation and gradient descent are stable. Optimisers are an active research area, and the recipes of particular runs, learning rates, batch sizes and schedules, are specific to their models and dates. Llama 3's settings are quoted here because they were published, not because they are the latest practice {as of 2026-12}.
