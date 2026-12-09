---
id: deepseek-v3
title: "DeepSeek-V3: what the famous training cost bought"
summary: A very large mixture-of-experts model trained for a reported few million dollars. How the arithmetic works, which design choices made it cheap, and what the famous figure leaves out.
asOf: 2026-12
order: 2
chapters: [economics, distributed-training, scaling-laws]
---

In late 2024 DeepSeek published a technical report on DeepSeek-V3, a model with 671 billion parameters [@deepseek-v3-2024]. One line in it, a training cost of 5.576 million dollars [@deepseek-v3-2024], travelled much further than the rest of the report. This case checks the arithmetic, explains how the run was so cheap, and sets out what the number does not include.

## The claim

DeepSeek reported 2.788 million H800 GPU-hours for the full training: 2.664 million for pre-training, 119 thousand for extending the context length, and 5 thousand for post-training [@deepseek-v3-2024]. Priced at an assumed 2 dollars per GPU-hour, that is 5.576 million dollars [@deepseek-v3-2024].

::: box calc Checking DeepSeek's arithmetic
The three stages sum to $2{,}664 + 119 + 5 = 2{,}788$ thousand GPU-hours [@derived], and $2.788 \times 10^6 \times 2 = 5.576$ million dollars [@derived]. The report is internally consistent.

DeepSeek says each trillion training tokens took 180 thousand GPU-hours, or 3.7 days on its 2,048 GPUs [@deepseek-v3-2024]. Check: $180{,}000 / 2{,}048 / 24 \approx 3.7$ days [@derived]. Pre-training used 14.8 trillion tokens [@deepseek-v3-2024], and $14.8 \times 180 = 2{,}664$ thousand GPU-hours [@derived], matching the pre-training figure. That is about $2{,}664{,}000 / 2{,}048 / 24 \approx 54$ days of the whole cluster [@derived], consistent with the report's "less than two months" [@deepseek-v3-2024].
:::

## Why it was cheap

Llama 3.1 405B took 30.84 million GPU-hours [@llama31-card], about eleven times as many as DeepSeek-V3 [@derived], for a model with fewer parameters. The difference comes mostly from one design choice.

DeepSeek-V3 is a [[mixture-of-experts]] model. Of its 671 billion parameters, only 37 billion are used for each token [@deepseek-v3-2024]. Training cost follows the parameters actually used, not the total.

::: box calc Compute follows active parameters
Using the rule of about six operations per parameter per training token from the scaling-laws chapter, DeepSeek-V3's pre-training needed about

$$
6 \times 37 \times 10^9 \times 14.8 \times 10^{12} \approx 3.3 \times 10^{24} \text{ FLOPs}
% [@derived]
$$

Llama 3 405B needed about $3.8 \times 10^{25}$ FLOPs [@llama3-2024], roughly 11.6 times more [@derived]. That ratio is close to the elevenfold difference in GPU-hours [@derived]: most of the saving is simply doing less arithmetic per token, not doing the same arithmetic more cheaply.
:::

Other choices helped:

- **FP8 training.** DeepSeek trained largely in 8-bit floating point and reported that its loss stayed within 0.25% of a BF16 baseline [@deepseek-v3-2024].
- **No tensor parallelism.** Pipeline and expert parallelism, with sharded optimizer state, avoided the most communication-heavy split [@deepseek-v3-2024].
- **Overlapping communication.** Spreading experts across servers made communication take about as long as computation, and DeepSeek's DualPipe schedule ran the two at the same time [@deepseek-v3-2024].
- **A stable run.** DeepSeek reported no irrecoverable loss spikes and no rollbacks during training [@deepseek-v3-2024], so little work was repeated.

::: box confusion A huge model that computes like a much smaller one
Parameter counts are often used as shorthand for how big, costly or capable a model is. For mixture-of-experts models they mislead. DeepSeek-V3 must store all 671 billion parameters [@deepseek-v3-2024], so its memory needs are those of a very large model. But each token passes through only 37 billion [@deepseek-v3-2024], so its arithmetic per token is that of a much smaller one.

When comparing models, ask two questions: how many parameters must be held in memory, and how many are used per token. Training cost and generation speed follow the second; the hardware needed to hold the model follows the first.
:::

## What the figure leaves out

DeepSeek was explicit: the costs "include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data" [@deepseek-v3-2024].

Left out, therefore, are the research runs that led to the design, the staff, the data work, and the purchase of the cluster itself. The 2 dollars per hour is an assumed rental price, not what DeepSeek paid [@deepseek-v3-2024]. For four models studied in detail by outside researchers, staff alone made up 29% to 49% of development cost [@cottier2024-costs].

## What it teaches

1. **Read the scope of a cost figure.** A final-run cost is useful and comparable, but it is not the cost of building a model.
2. **Active parameters drive compute.** Mixture-of-experts models change the link between size and cost.
3. **Efficiency is many small choices.** Number formats, parallelism and scheduling each contribute, on top of the architecture.

::: box connects Where this connects
- The [economics](#/chapters/economics) chapter puts training costs in context.
- The [distributed training](#/chapters/distributed-training) chapter explains expert parallelism and DualPipe.
- The [scaling laws](#/chapters/scaling-laws) chapter explains the six-FLOPs-per-parameter rule.
:::
