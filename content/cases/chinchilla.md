---
id: chinchilla
title: "Chinchilla against Gopher: the same budget, spent differently"
summary: DeepMind trained a much smaller model than its own flagship, on far more data, for the same compute, and it won. How one experiment changed how models are sized.
asOf: 2026-12
order: 3
chapters: [scaling-laws, training, economics]
---

Scaling laws say how much better a model gets with more compute. They also say how to spend a fixed amount: on a bigger model, or on more training data. This case is about the experiment that changed the standard answer.

## The setting

Following Kaplan and colleagues at OpenAI [@kaplan2020] and the setup of GPT-3, many large models of the time were trained on about 300 billion tokens, putting most of any extra compute into a bigger model [@hoffmann2022-chinchilla]. DeepMind's Gopher was one: 280 billion parameters trained on 300 billion tokens [@hoffmann2022-chinchilla].

DeepMind then fitted scaling laws of its own, with more and larger training runs, and reached a different conclusion: model size and training tokens should grow at roughly the same rate. In the paper's words, "for every doubling of model size the number of training tokens should also be doubled" [@hoffmann2022-chinchilla].

## The test

To test the claim, they trained Chinchilla: 70 billion parameters on 1.4 trillion tokens, using the same compute budget as Gopher [@hoffmann2022-chinchilla].

::: box calc Same compute, different split
With the rule of about six operations per parameter per token [@kaplan2020]:

- Gopher: $6 \times 280 \times 10^9 \times 300 \times 10^9 \approx 5.0 \times 10^{23}$ FLOPs [@derived].
- Chinchilla: $6 \times 70 \times 10^9 \times 1.4 \times 10^{12} \approx 5.9 \times 10^{23}$ FLOPs [@derived].

The paper puts both at about $5.76 \times 10^{23}$ [@hoffmann2022-chinchilla]; the rough rule lands close. The budgets match, but the split is very different. Gopher saw about one token per parameter, $300 / 280 \approx 1.1$ [@derived]. Chinchilla saw about twenty, $1{,}400 / 70 = 20$ [@derived].
:::

{{explorer scaling preset="chinchilla"}}

## The result

Chinchilla outperformed Gopher, and also GPT-3 and other large models of the time, across a wide range of tasks [@hoffmann2022-chinchilla]. On the MMLU benchmark, Chinchilla scored 67.6% against Gopher's 60.0% in five-shot evaluation [@hoffmann2022-chinchilla].

It was also cheaper to use. A model a quarter the size needs about a quarter of the arithmetic and memory traffic for every token it generates [@derived]. The paper notes Chinchilla uses substantially less compute for fine-tuning and inference [@hoffmann2022-chinchilla].

::: box confusion Compute-optimal is not the same as best to deploy
Chinchilla's rule answers one question: for a fixed training budget, what model gives the lowest loss? It says nothing about the cost of using the model afterwards.

If a model will serve billions of requests, a smaller model trained on far more tokens than the compute-optimal amount can be the better buy. It costs more to train than necessary for its loss, but much less to run. Llama 3 405B, for example, was trained on 15.6 trillion tokens [@llama3-2024], about 38 tokens per parameter [@derived], nearly twice Chinchilla's ratio.

So when someone says a model is "over-trained", it is often deliberate, not a mistake.
:::

## A small inconsistency

The abstract gives Chinchilla's MMLU score as 67.5% [@hoffmann2022-chinchilla], while the results table gives 67.6% [@hoffmann2022-chinchilla]. The difference is negligible, but it is a reminder to quote the table, where the measurement is reported in full, and not the summary.

## How the two laws differ

The disagreement between the two papers comes down to one exponent. Both write the compute-optimal model size as growing like a power of compute, $N_{opt} \propto C^a$. Kaplan and colleagues' fit implied $a \approx 0.73$, while DeepMind's three approaches gave $a$ between 0.46 and 0.50 [@hoffmann2022-chinchilla].

::: box calc What a tenfold budget buys
With ten times the compute:

- Under $a = 0.73$, the model grows by $10^{0.73} \approx 5.4$ times and the data by $10^{0.27} \approx 1.9$ times [@derived].
- Under $a = 0.50$, both grow by $10^{0.5} \approx 3.2$ times [@derived].

The Chinchilla paper itself summarises Kaplan's recommendation as 5.5 times the model and 1.8 times the tokens [@hoffmann2022-chinchilla], close to these rounded figures. Repeated over several generations of models, the difference compounds into very different models for the same money.
:::

DeepMind attributed part of the difference to method. Kaplan's analysis used a fixed number of training tokens and learning-rate schedule for all models, while DeepMind matched the schedule to each run's length; and most of DeepMind's runs had over 500 million parameters, against under 100 million for most of Kaplan's [@hoffmann2022-chinchilla].

## What it teaches

1. **Scaling laws are fits, not facts of nature.** Two careful teams fitted different laws, and the choice changed how billions of dollars of compute were spent.
2. **Test a law by betting on it.** Chinchilla was a direct, matched-compute test, and its result was decisive.
3. **Training cost is not the whole cost.** The rule optimises training. Deployment changes the answer.

::: box connects Where this connects
- The [scaling laws](#/chapters/scaling-laws) chapter explains the fitted law and IsoFLOP curves.
- The [economics](#/chapters/economics) chapter compares the costs of training and serving.
- The [evaluation](#/chapters/evaluation) chapter discusses MMLU and its limits.
:::
