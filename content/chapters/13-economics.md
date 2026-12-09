---
id: economics
title: Economics and supply chain
number: 13
part: world
asOf: 2026-12
summary: What it costs to train a model and to serve it, where the money goes, and why a few parts of the supply chain have become matters of national policy.
---

Part II described the machine. This chapter puts prices on it. The numbers are less certain than those in earlier chapters, because companies publish little about their costs. Where a figure is an estimate, by a lab or by outside researchers, this chapter says whose estimate it is.

## What a training run costs

The simplest way to cost a training run is to count GPU-hours and multiply by a price per hour.

::: box calc Pricing Llama 3.1 405B
Meta reported that training Llama 3.1 405B took 30.84 million H100 GPU-hours [@llama31-card]. DeepSeek, costing its own model, assumed a rental price of 2 dollars per GPU-hour [@deepseek-v3-2024]. At that price,

$$
30.84 \times 10^6 \times 2 \approx 62 \text{ million dollars}
% [@derived]
$$

This counts only the final run, priced as if the GPUs were rented [@derived]. Meta owns its hardware, so its actual accounting differs.
:::

Researchers at Epoch AI and Stanford built a more careful model, counting the purchase price of chips, servers and networking spread over their useful life, plus energy [@cottier2024-costs]. By that method, the most expensive publicly announced runs in their data were GPT-4 at about 40 million dollars and Gemini Ultra at about 30 million [@cottier2024-costs]. Pricing the same runs at cloud rental rates gave costs about twice as large on average [@cottier2024-costs].

The trend matters more than any single figure. They found the cost of the most compute-intensive training runs grew about 2.4 times per year from 2016 [@cottier2024-costs]. If that continued, the largest runs would cost more than a billion dollars by 2027 [@cottier2024-costs].

::: box confusion The cost of the final run is not the cost of the model
DeepSeek reported that training DeepSeek-V3 took 2.788 million H800 GPU-hours, which it valued at 5.576 million dollars at its assumed 2 dollars per hour [@deepseek-v3-2024]. The figure was widely repeated as the cost of building the model. DeepSeek itself said it covers only the official training run and excludes prior research and ablation experiments [@deepseek-v3-2024].

The excluded part is large. For four models the Epoch and Stanford team studied in detail, the staff who built them accounted for 29% to 49% of the total cost of development, counting equity [@cottier2024-costs]. Experiments before the final run add more. A lab's spending on a model can be many times the cost of its last run.
:::

### Where the money goes

For those four models, computing hardware made up 47% to 64% of total cost, and energy only 2% to 6% [@cottier2024-costs]. Within the hardware, the accelerator chips dominate; other server parts added 15% to 22% and the network between servers 9% to 13% [@cottier2024-costs].

::: box calc Electricity is a small share
Take Llama 3.1 405B's 30.84 million GPU-hours [@llama31-card]. Charge each GPU an eighth of a DGX H100's 10.2 kW maximum [@nvidia-dgx-h100], at an assumed 80% average load [@assume], and Google's fleet PUE of 1.09 [@google-pue]: about 1.11 kW per GPU [@derived].

That is about $30.84 \times 10^6 \times 1.11 \approx 34{,}000$ MWh [@derived]. At the US industrial average of 9.52 cents per kWh [@eia-epm-5-6a], it costs about 3.3 million dollars [@derived], roughly 5% of the 62 million dollar rental estimate [@derived]. That is within the 2% to 6% range the Epoch and Stanford team found [@cottier2024-costs].
:::

Hardware also loses value fast, because each new generation does more per dollar. The same study depreciated hardware by 0.14 orders of magnitude a year, so a cluster used a year after its chips came out was valued at about 72% of its purchase price [@cottier2024-costs].

## Who gets paid

Most of the money for AI hardware flows to a few suppliers, and NVIDIA's published results show the scale.

::: box calc NVIDIA's data centre business
In its fiscal year ending January 2026, NVIDIA's revenue was 215.9 billion dollars, of which 193.7 billion came from its Data Center segment [@nvidia-results-q4fy26]: about 90% [@derived]. The year before, total revenue was 130.5 billion [@nvidia-results-q4fy25].

In the quarter ending October 2026 alone, Data Center revenue was 107.6 billion dollars [@nvidia-results-q3fy27]. At the rental-price estimate above, that is the cost of about 1,700 training runs the size of Llama 3.1 405B [@derived].
:::

::: box confusion A chip's price is not its cost
NVIDIA's gross margin in that quarter was 74.8% [@nvidia-results-q3fy27]. Roughly, for each dollar of sales, about 25 cents was the direct cost of making and delivering the product [@derived]; the rest pays for research, operations, taxes and profit.

So when an AI lab says hardware dominates its costs, much of that money is the chip designer's margin, not the cost of silicon.
:::

## The cost of a token

Serving is priced per token. The cost depends less on the hourly price of a GPU than on how many tokens each GPU-hour produces, which is set by everything in the inference chapter: model size, batching, number formats, and how much of the time the GPUs are busy.

{{explorer tokencost}}

::: box calc Serving versus training
Serving Llama 3 405B in FP8 on eight GPUs, with sixteen conversations at once and the GPUs busy half the time, costs about 9 dollars per million tokens at the assumed rental price, by the explorer's lower-bound estimate [@derived].

Llama 3 405B was trained on 15.6 trillion tokens [@llama3-2024]. Generating that many tokens at 9 dollars per million would cost about 140 million dollars [@derived], more than twice the 62 million dollar estimate for training. A widely used model can cost more to serve than to train.
:::

{{explorer tokencost preset="alone"}}

The same GPU serving one user at a time costs about twenty times more per token than when it serves sixty-four [@derived]. The economics of serving are mostly the economics of keeping GPUs full.

## The supply chain

An AI accelerator passes through several specialised industries before it reaches a data centre. Chip designers lay out the logic. Foundries manufacture the chips on the most advanced processes. High bandwidth memory is made separately and packaged beside the processor. Servers, networks and buildings come last.

Several of these steps are so concentrated, and so hard to replicate, that governments now treat them as strategic. The clearest evidence is what export rules target. In December 2024 the United States added controls on chipmaking equipment, on producing advanced-node chips, and on certain high bandwidth memory [@bis-2024-hbm]. In January 2026 it allowed case-by-case licences for exports of NVIDIA's H200 and less advanced chips to China, provided exporters certified, among other things, that this would not divert foundry capacity from US customers [@bis-2026-h200]. The governance chapter returns to these rules.

::: deeper engineer
**Owning versus renting.** A lab that owns its GPUs pays the purchase price up front and then only for power, space and staff. Its effective hourly cost depends on how long it keeps the hardware and how fully it uses it. Rental prices bundle these, plus the cloud provider's margin, which is why the rental method gives higher training costs than amortising purchased hardware [@cottier2024-costs].

**Utilisation is the lever.** Both training and serving costs scale inversely with utilisation. A training run at 40% MFU instead of 30% costs a quarter less [@derived]. A serving fleet that is busy 80% of the time instead of 40% halves its cost per token [@derived].
:::

::: deeper code
The cost per million tokens in a few lines:

```python cite=derived
def cost_per_million(price_per_gpu_hour, gpus, tokens_per_second, busy_share):
    tokens_per_hour = tokens_per_second * 3600 * busy_share
    return price_per_gpu_hour * gpus / tokens_per_hour * 1e6

# Llama 3 8B, 64 conversations, one GPU: about 4,250 tokens per second at best
print(cost_per_million(2.0, 1, 4250, 0.5))   # about 0.26 dollars
```
:::

::: box history From research budgets to capital projects
Training costs have grown about 2.4 times a year since 2016 [@cottier2024-costs], turning model training from a research expense into a capital project. NVIDIA's revenue rose from 130.5 billion dollars in fiscal 2025 [@nvidia-results-q4fy25] to 215.9 billion in fiscal 2026 [@nvidia-results-q4fy26], driven by its data centre segment.
:::

::: box why Why this matters
Cost determines who can build frontier models and who can afford to use them. If training costs keep rising faster than budgets, fewer and fewer organisations can afford to train frontier models. If serving costs keep falling, more people can use them. Both trends shape the policy questions in the rest of Part III.
:::

::: box connects Where this goes next
- The [energy](#/chapters/energy) chapter looks at the power behind these costs, which is a small share of the money but a large physical demand.
- The [safety and governance](#/chapters/safety-governance) chapter covers the export rules mentioned here.
- The [inference](#/chapters/inference) chapter explains the serving speeds the cost explorer uses.
:::

## What ages fastest

Revenue figures, rental prices and export rules change every quarter {as of 2026-12}. The cost estimates here rely on one study and on prices that a lab assumed for its own model, not on market quotes. The structure, hardware dominating, energy a small share, utilisation as the main lever, changes slowly.
