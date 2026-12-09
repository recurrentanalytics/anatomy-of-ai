---
id: scaling-laws
title: Scaling laws
number: 6
part: model
asOf: 2026-12
summary: Loss falls predictably as models, data and compute grow. How those predictions are made, how they changed the way models are built, and where they stop telling you what you want to know.
---

Training a large model costs months of time on thousands of GPUs. Nobody can afford to try several sizes at full scale and keep the best. So labs train many small models, fit a formula to the results, and use it to predict what a large one will do. Those formulas are [[scaling-law|scaling laws]].

They are among the most consequential findings in modern AI, because they turned building larger models from a gamble into an investment with a forecast. This chapter explains what they say, how they are measured, and what they leave out.

## Power laws

In 2020, Kaplan and colleagues trained many transformers of different sizes on different amounts of data and measured their loss, the cross-entropy from the training chapter [@kaplan2020]. Plotted on logarithmic axes, the results fell on straight lines [@kaplan2020]. A straight line on log axes is a power law. For model size alone, with enough data:

$$
L(N) = \left(\frac{N_c}{N}\right)^{0.076} % [@kaplan2020]
$$

where $N$ counts parameters outside the embedding tables and $N_c$ is a fitted constant [@kaplan2020]. Similar lines held for data and for compute [@kaplan2020].

::: box calc What a small exponent means
With $L \propto N^{-0.076}$ [@kaplan2020], doubling the model multiplies the loss by $2^{-0.076} \approx 0.949$, about 5% lower [@derived]. Ten times the parameters gives $10^{-0.076} \approx 0.84$, about 16% lower [@derived].

So each tenfold increase buys a similar, modest improvement. To keep improving at a steady rate, models must grow by multiples, not by additions. That is why model sizes and training budgets have grown by orders of magnitude rather than by percentages.
:::

Two features make these lines useful. They are smooth, so a fit to small models extends to larger ones. And they held over many orders of magnitude, so the extrapolation was not a leap into the unknown.

## How to spend a budget

The practical question is not "how big a model?" but "given a fixed amount of compute, how should it be split?" Training compute is about $6ND$, six times parameters times tokens [@kaplan2020], so a bigger model means fewer tokens for the same budget, and the reverse.

Kaplan's 2020 analysis concluded that most of any extra compute should go into model size, with data growing much more slowly [@kaplan2020]. Models of that period were trained accordingly. GPT-3 had 175 billion parameters and was trained on 300 billion tokens [@brown2020-gpt3], fewer than two tokens per parameter [@derived].

In 2022, Hoffmann and colleagues revisited the question with a different experimental design, and reached a different answer: parameters and tokens should grow in roughly equal proportion [@hoffmann2022-chinchilla]. They trained models of many sizes at each of several fixed budgets. Each budget gives an [[isoflop|IsoFLOP curve]]: small models trained on many tokens at one end, large models on few at the other, and a lowest point between them [@hoffmann2022-chinchilla].

To test the claim, they trained Chinchilla: 70 billion parameters on 1.4 trillion tokens, about the same compute as their earlier 280-billion-parameter model Gopher, which had seen 300 billion tokens [@hoffmann2022-chinchilla]. Chinchilla outperformed Gopher, and GPT-3, across their evaluations [@hoffmann2022-chinchilla].

::: box calc Twenty tokens per parameter
The Chinchilla paper's own table of [[compute-optimal]] sizes pairs 1 billion parameters with 20.2 billion tokens and 10 billion with 205.1 billion [@hoffmann2022-chinchilla]. That is about 20 tokens per parameter [@derived]. Chinchilla itself, at $1.4 \times 10^{12} / 70 \times 10^{9}$, is exactly 20 [@derived].

Compare Gopher: $300 \times 10^9 / 280 \times 10^9 \approx 1.1$ tokens per parameter [@derived]. By this measure, Gopher was more than ten times too large for its budget.

Check the budgets with $6ND$ [@kaplan2020]. Gopher: $6 \times 280 \times 10^9 \times 300 \times 10^9 \approx 5.0 \times 10^{23}$ FLOPs [@derived]. The paper reports $5.76 \times 10^{23}$ [@hoffmann2022-chinchilla]; the 6ND rule leaves out attention and other smaller costs, so it runs low by about 13% here [@derived].
:::

### A formula for the loss

Hoffmann and colleagues also fitted one formula to all their runs [@hoffmann2022-chinchilla]:

$$
L(N, D) = E + \frac{A}{N^{0.34}} + \frac{B}{D^{0.28}}, \qquad E = 1.69,\; A = 406.4,\; B = 410.7 % [@hoffmann2022-chinchilla]
$$

The three terms have a plain reading. $E$ is the loss no model can beat: text is partly unpredictable, and no amount of size or data removes that. The second term is the penalty for a model too small to represent the patterns. The third is the penalty for having seen too little data to learn them.

{{explorer scaling}}

{{explorer scaling preset="chinchilla"}}

::: box calc Gopher against Chinchilla, by the formula
For Gopher, $N = 280 \times 10^9$ and $D = 300 \times 10^9$ [@hoffmann2022-chinchilla]. The terms are $406.4 / N^{0.34} \approx 0.052$ and $410.7 / D^{0.28} \approx 0.251$, so $L \approx 1.69 + 0.052 + 0.251 = 1.993$ [@derived].

For Chinchilla, $N = 70 \times 10^9$ and $D = 1.4 \times 10^{12}$ [@hoffmann2022-chinchilla]. The terms are about $0.084$ and $0.163$, so $L \approx 1.937$ [@derived].

Gopher's loss is dominated by the data term: it was starved of tokens. Chinchilla trades a larger model penalty for a much smaller data penalty, and comes out lower [@derived].
:::

The paper used three different methods, and they agree that parameters and data should grow together but differ in detail; the fitted formula favours smaller models than the other two [@hoffmann2022-chinchilla]. The explorer uses the formula because it gives a loss for any choice, not because it is the most accurate of the three.

::: box confusion A scaling law is not a law of nature
**The wrong idea:** scaling laws are fixed rules, like gravity, that hold for any model.

**What is actually going on:** they are fits to experiments, valid for the architecture, data, tokenizer and training recipe they were measured on. Kaplan and Hoffmann measured the same kind of model and reached different conclusions about how to spend compute. Hoffmann and colleagues point to one cause: Kaplan's runs all used the same learning-rate schedule and number of training tokens, rather than a schedule matched to each run's length [@hoffmann2022-chinchilla]. Change the data or the tokenizer and the constants change. Each lab refits them for its own setup, as Meta did for Llama 3 [@llama3-2024]. The finding that holds up is the shape: smooth, predictable improvement with scale, over a very wide range.
:::

## How labs use them now

The Llama 3 paper shows the method at work. The team trained models between 40 million and 16 billion parameters, at budgets from $6 \times 10^{18}$ to $10^{22}$ FLOPs, found the lowest point of each IsoFLOP curve, and fitted how the optimal number of tokens grows with compute [@llama3-2024]. Extrapolated to their budget of $3.8 \times 10^{25}$ FLOPs, the fit suggested a model of 402 billion parameters on 16.55 trillion tokens [@llama3-2024]. They trained 405 billion on 15.6 trillion [@llama3-2024].

::: box calc An extrapolation over three and a half orders of magnitude
The largest scaling-law run used $10^{22}$ FLOPs [@llama3-2024]. The flagship used $3.8 \times 10^{25}$ [@llama3-2024], which is $3{,}800$ times more, or about 3.6 orders of magnitude [@derived].

Their fit implies about $16.55 \times 10^{12} / 402 \times 10^9 \approx 41$ tokens per parameter [@derived], about twice the Chinchilla ratio. Different data and a different tokenizer give different constants, as the confusion box above warned.
:::

They went further. Loss is not what anyone cares about; benchmark scores are. So they related the compute to the loss on each benchmark's answers, then the loss to accuracy, using a curve fitted on smaller models and on Llama 2 [@llama3-2024]. The prediction only slightly underestimated the final model's score [@llama3-2024].

### Beyond compute-optimal

Compute-optimal minimises the cost of training. But a model is trained once and used millions of times, and a smaller model is cheaper every time it runs. So it can pay to train a smaller model for far longer than the formula recommends. Llama 3's smaller models were trained for much longer than compute-optimal, and the paper reports they perform better than compute-optimal models with the same cost to run [@llama3-2024].

{{explorer scaling preset="overtrained"}}

::: box calc Training cost against running cost
Generating a token costs about $2N$ FLOPs [@kaplan2020]. A model of 70 billion parameters costs $70 / 8 \approx 8.8$ times as much per token as one of 8 billion [@derived].

Suppose a model serves $10^{13}$ tokens over its life [@assume]. At 8 billion parameters that is $2 \times 8 \times 10^9 \times 10^{13} = 1.6 \times 10^{23}$ FLOPs [@derived], about a quarter of Chinchilla's whole training budget of roughly $5.9 \times 10^{23}$ [@derived]. At heavy use, running costs rival training costs, and a smaller model trained longer can be the better deal.
:::

::: box confusion Smooth loss does not mean smooth abilities
**The wrong idea:** if loss falls smoothly with scale, every skill must improve smoothly too.

**What is actually going on:** loss averages over every token. A specific ability, measured by a benchmark scored right or wrong, can stay near chance across many sizes and then rise quickly. Llama 3's forecasting method assumed exactly this kind of S-shaped relation between loss and accuracy [@llama3-2024]. Whether such jumps are real thresholds or artefacts of all-or-nothing scoring depends on the task and the metric, and is debated. The safe statement is that loss is predictable and specific abilities are harder to forecast.
:::

::: deeper engineer
**Finding the optimum from the formula.** Substitute $D = C / 6N$ into the loss and set its derivative with respect to $N$ to zero [@derived]. The result is $N_\text{opt} = G \, (C/6)^{\beta / (\alpha + \beta)}$ with $G = (\alpha A / \beta B)^{1 / (\alpha + \beta)}$ [@derived]. With $\alpha = 0.34$ and $\beta = 0.28$ [@hoffmann2022-chinchilla], the exponent is $0.28 / 0.62 \approx 0.45$ [@derived], so the optimal size grows roughly as the square root of compute, and the tokens take the other half. The explorer computes it exactly this way.

**IsoFLOP minima are flat.** Near the optimum, the curve is shallow: a model somewhat larger or smaller than optimal loses little. Llama 3 reports that its IsoFLOP curves become flatter around the minimum as compute grows [@llama3-2024]. That flatness is what makes it cheap to deviate from compute-optimal for other reasons, such as running cost.

**What counts as a token.** All of these fits assume fresh data. Repeating data gives diminishing returns, and the largest training sets are approaching the amount of useful public text, so how data repeats and how synthetic data counts are active questions {as of 2026-12}.

**Learning-rate schedules interact.** A model's loss at a given step depends on where it is in its schedule. Fitting scaling laws requires each run to complete its own schedule, which is why labs train many separate small models rather than reading points off one long run.
:::

::: deeper code
Fitting a power law takes one line of linear regression on logarithms:

```python cite=assume
import numpy as np

N = np.array([1e7, 3e7, 1e8, 3e8, 1e9])          # model sizes you trained
L = np.array([4.10, 3.71, 3.33, 3.02, 2.74])      # their final losses

slope, intercept = np.polyfit(np.log(N), np.log(L), 1)
alpha = -slope                                     # L is about c * N**(-alpha)
predict = lambda n: np.exp(intercept) * n ** -alpha
print(alpha, predict(1e11))                        # extrapolate 100x
```

The numbers above are invented to show the method. Real fits include the irreducible term $E$, which makes them nonlinear, and need care with how each run's learning-rate schedule was set. The Chinchilla paper fits its formula by minimising a Huber loss on the logarithms of the losses, which is less sensitive to outlying runs [@hoffmann2022-chinchilla].
:::

::: box history From bigger to better balanced
Kaplan's 2020 paper suggested putting most extra compute into model size [@kaplan2020], and the large models that followed, such as GPT-3 [@brown2020-gpt3], were trained on relatively few tokens per parameter. The 2022 Chinchilla paper argued that those models were oversized for their budgets [@hoffmann2022-chinchilla], and later open models were trained on far more data. By 2024, Llama 3 had pushed its smaller models far past compute-optimal on purpose, for cheaper use [@llama3-2024].
:::

::: box why Why this matters
Scaling laws are why companies commit billions to a single training run: they can predict, within limits, what they will get. They are also why the industry's demand for chips, data centres and electricity, the subjects of Parts II and III, has grown so fast. If loss improves by a constant factor for each tenfold increase in compute, steady progress needs exponential spending.
:::

::: box connects Where this goes next
- The [evaluation](#/chapters/evaluation) chapter asks how well loss and benchmarks reflect what models can do.
- The [GPU](#/chapters/gpu) and [distributed training](#/chapters/distributed-training) chapters show what it takes to supply the compute.
- The [economics](#/chapters/economics) chapter puts prices on the budgets.
:::

## What ages fastest

The specific constants are tied to particular models, data and tokenizers, and every lab's are different. The ratio of tokens to parameters in practice keeps moving as running costs, data limits and new training methods change the calculation {as of 2026-12}. The shape of the curves has been the durable part.
