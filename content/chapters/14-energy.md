---
id: energy
title: Energy and the grid
number: 14
part: world
asOf: 2026-12
summary: How much electricity AI uses, from one answer to one training run to a whole campus, what the published numbers do and do not include, and why the grid cares about more than the total.
---

AI's energy use attracts strong claims in both directions. Most of the disagreement comes from what is being counted. This chapter builds up from measurements that can be checked, and is explicit about where they stop.

One limit should be stated at the start. The most cited national estimates, from Lawrence Berkeley National Laboratory and the International Energy Agency, could not be retrieved and checked for this edition {as of 2026-12}. The chapter therefore does not quote national totals for data centre electricity. It uses figures from labs, operators and the US Energy Information Administration instead.

## The energy of a training run

::: box calc Training Llama 3.1 405B
Meta reported 30.84 million H100 GPU-hours for Llama 3.1 405B, with each GPU rated at 700 W [@llama31-card]. The GPUs alone, at that rating, would use

$$
30.84 \times 10^6 \times 0.7 \text{ kW} \approx 21{,}600 \text{ MWh}
% [@derived]
$$

Counting each GPU's share of its server and the building's overhead, as in the economics chapter, gives about 34,000 MWh [@derived].

For comparison, GPT-3's training was estimated at 1,287 MWh [@patterson2021-carbon]. Llama 3.1 405B used roughly 26 times as much [@derived].
:::

Is that a lot? It depends on the yardstick.

::: box calc Against the national grid
US utility-scale power plants generated 4,425 TWh in 2025 [@eia-epm-1-1]. The 34,000 MWh of the Llama 3.1 405B run is 0.034 TWh, about 0.0008% of a year's generation [@derived].

A training cluster runs continuously, though, and is used for run after run. The 16,000-GPU cluster from the datacentre chapter draws about 18 MW, which over a year is about 160,000 MWh [@derived], about 0.004% of US generation [@derived]. A campus drawing one gigawatt [@assume] would use about 8.8 TWh a year, about 0.2% [@derived].
:::

A single run is small against a national grid. Growth is the question: many sites, each far larger than the clusters of a few years ago.

## The energy of an answer

Serving runs all the time, for every user, so the energy of one answer matters when multiplied by billions.

Google measured its own service. The median text prompt to its Gemini Apps in May 2025 used 0.24 Wh of energy, produced 0.03 g of CO2-equivalent, and consumed 0.26 mL of water [@elsworth2025-google]. Google reported that software and hardware improvements cut energy per median prompt 33 times over one year [@elsworth2025-google].

The breakdown is instructive. The AI accelerators themselves accounted for 0.14 Wh, 58% of the total; the host CPUs and memory 0.06 Wh; and idle machines kept ready for traffic and the data centre overhead 0.02 Wh each [@elsworth2025-google].

{{explorer answerenergy}}

::: box calc From one prompt to a power plant
Suppose a service answers one billion prompts a day [@assume] at Google's measured 0.24 Wh each [@elsworth2025-google]. That is $10^9 \times 0.24 = 2.4 \times 10^8$ Wh, or 240 MWh a day [@derived]. Spread over 24 hours, the average draw is 10 MW [@derived].

Each answer is tiny. The total is a mid-sized industrial load, running all the time, and it grows with every user and every longer answer.
:::

{{explorer answerenergy preset="big"}}

::: box confusion Per-prompt figures depend on what you count
Google's paper makes the point itself. Measured more narrowly, counting only the busy accelerators and the host machines on a sample of highly utilised servers, the same median prompt used 0.10 Wh, not 0.24 [@elsworth2025-google]. The full figure is 2.4 times larger [@elsworth2025-google].

Outside studies of the same open model can differ even more. The paper notes that published estimates for Llama 3.1 70B range from about 580 to about 3,600 prompts per kWh, a sixfold spread [@elsworth2025-google]. Before comparing two figures, check what each includes: accelerators only or whole servers, busy machines or idle ones too, the building's overhead or not, and how long the answers were.

Note too that the median prompt is not the average one. A few long answers, or reasoning models that generate many hidden tokens, can use far more.
:::

## Emissions

Energy becomes emissions through the electricity supply, and there are two accepted ways to count.

::: box confusion Zero emissions and thousands of tonnes, for the same run
Meta reported location-based emissions of 8,930 tonnes of CO2-equivalent for training Llama 3.1 405B, and market-based emissions of zero [@llama31-card]. Both are correct.

Location-based accounting uses the average emissions of the grid where the electricity was consumed. Market-based accounting credits renewable energy the company has bought; Meta matches all its electricity use with renewable purchases, so its market-based figure is zero [@llama31-card]. The first tells you what the local grid emitted to supply the load. The second tells you what the company paid for. A headline that quotes only one is telling half the story.
:::

## What the grid sees

To a power grid, an AI data centre differs from most loads in three ways.

1. **Size in one place.** A single site can draw tens or hundreds of megawatts, comparable to a town, from one connection.
2. **Constant demand.** Training and serving run day and night, so the load does not fall at night the way homes and offices do.
3. **Sudden swings.** During training, all the GPUs pause and resume together, and Meta reported that a whole data centre's power can swing by tens of megawatts almost instantly [@llama3-2024].

New power plants and transmission lines can take years to plan and build. Matching them to fast-growing, concentrated demand, more than the total energy, is where much of the practical tension lies.

{{explorer power preset="llama"}}

::: deeper engineer
**Where the overhead goes.** PUE captures cooling and power conversion, but not the host CPUs, memory and idle capacity a serving fleet also needs. In Google's measurement, total serving energy was 1.72 times the accelerators' own energy [@elsworth2025-google].

**Water.** Data centres use water mainly for evaporative cooling, and the amount varies greatly with climate and cooling design. Google's 0.26 mL per median prompt [@elsworth2025-google] is a fleet figure for one company.

**Efficiency gains are real but not the whole story.** A 33-fold fall in energy per prompt in a year [@elsworth2025-google] shows how fast efficiency can improve. Whether total energy falls depends on whether usage grows faster.
:::

::: deeper code
Energy per answer from serving speed, as the explorer computes it:

```python cite=derived
def wh_per_answer(gpus, kw_per_gpu, pue, step_seconds, batch, tokens):
    joules_per_token = gpus * kw_per_gpu * 1000 * pue * step_seconds / batch
    return joules_per_token * tokens / 3600

# Llama 3 8B, one H100, 64 conversations, about 15 ms per step
print(wh_per_answer(1, 1.02, 1.09, 0.015, 64, 500))   # about 0.036 Wh
```
:::

::: box history From one model's footprint to grid planning
Early studies of AI's energy, such as the 2021 estimate of 1,287 MWh for GPT-3 [@patterson2021-carbon], looked at single training runs. As usage grew, attention shifted to serving and to measured per-prompt figures like Google's [@elsworth2025-google], and then to the grid connections that new sites need.
:::

::: box why Why this matters
Energy links AI to climate goals, electricity prices and local planning. Good decisions need numbers whose boundaries are clear. A per-prompt figure, a training-run figure and a national total answer different questions, and mixing them is the most common way the debate goes wrong.
:::

::: box connects Where this goes next
- The [datacentre](#/chapters/datacentre) chapter explains PUE and the power drawn by servers and racks.
- The [economics](#/chapters/economics) chapter shows why energy is a small share of cost even when it is a large physical demand.
- The [safety and governance](#/chapters/safety-governance) chapter covers how governments are responding to AI more broadly.
:::

## What ages fastest

Per-prompt energy is falling fast while usage grows, and estimates of national data centre demand are revised often {as of 2026-12}. National estimates from LBNL and the IEA could not be checked for this edition and are left out. The figures here are for particular models, sites and dates.
