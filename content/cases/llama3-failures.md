---
id: llama3-failures
title: "Fifty-four days of failures: training Llama 3"
summary: Meta logged every interruption during part of its largest training run. The record shows why reliable parts make an unreliable whole, and why a table in a paper deserves a second look.
asOf: 2026-12
order: 1
chapters: [datacentre, distributed-training]
---

Few labs publish what goes wrong while they train a model. Meta did, for a 54-day stretch of pre-training Llama 3 405B on a cluster of about sixteen thousand H100 GPUs [@llama3-2024]. This case follows that record.

## The setting

Llama 3 405B was trained in a synchronous job: every GPU takes each step together, and they exchange data many times per step [@llama3-2024]. That makes the job fragile. In Meta's words, a single GPU failure may require restarting the entire job [@llama3-2024].

The job survives failures by saving checkpoints and restarting from the last one. Each restart loses the work done since the checkpoint, plus the time taken to restart.

## The record

During the 54-day snapshot there were 466 interruptions [@llama3-2024].

- **47 were planned**, for automated maintenance such as firmware upgrades or for changes operators made deliberately [@llama3-2024].
- **419 were unexpected** [@llama3-2024]. Meta attributed about 78% of them to confirmed or suspected hardware problems [@llama3-2024].
- **Three needed significant manual intervention.** Automation handled the rest [@llama3-2024].

Despite this, Meta reported more than 90% effective training time, meaning the share of elapsed time spent on useful training [@llama3-2024].

::: box calc How often, and how reliable is each part?
54 days is $54 \times 24 = 1{,}296$ hours [@derived]. With 466 interruptions, the job stopped on average once every $1{,}296 / 466 \approx 2.8$ hours [@derived]. Counting only the 419 unexpected ones, about once every 3.1 hours [@derived].

Now look from the side of one GPU. The table of causes lists 268 interruptions in its GPU categories [@llama3-2024], across about 16,000 GPUs [@llama3-2024]. If those were spread evenly, one GPU caused an interruption about once every

$$
\frac{16{,}384 \times 54}{268} \approx 3{,}300 \text{ days}
% [@derived]
$$

or roughly once in nine years [@derived], taking 16,384 as the GPU count [@assume]. Each GPU is quite reliable. Sixteen thousand of them together fail every few hours.
:::

## What failed

Meta's table of root causes lists them in detail [@llama3-2024]. The largest categories were faulty GPUs, with 148 interruptions, and failures of the GPUs' HBM3 memory, with 72 [@llama3-2024]. Software bugs caused 54, and network switches and cables 35 [@llama3-2024]. Rarer causes included silent data corruption, power supplies, SSDs and CPUs [@llama3-2024].

Some failures do not stop anything. A GPU that still works but runs slowly, a straggler, can slow thousands of others that wait for it in every exchange, and Meta built tools to find them [@llama3-2024].

::: box confusion The table does not add up
Read the table of root causes closely and the numbers disagree. The interruption counts sum to 419, matching the text [@derived]. But the percentages beside them sum to only about 95% [@derived]. The gap is in the first row: 148 of 419 is 35.3%, while the table prints 30.1% [@derived].

The error carries into the text, which says GPU issues were 58.7% of unexpected interruptions [@llama3-2024]. That figure is the sum of the printed GPU percentages; summing the GPU counts instead gives 268 of 419, about 64% [@derived]. The conclusion does not change: GPUs were the largest category of failures [@llama3-2024]. But this is a small example of why this atlas checks numbers against each other, even in a careful primary source.
:::

## The environment

Two effects came from the physical world, not from broken parts.

Throughput varied by 1% to 2% over the day, because hotter midday temperatures changed how the GPUs managed their voltage and clock speed [@llama3-2024].

And because all the GPUs pause and resume together, for checkpoints, collective communication, or starting and stopping the job, the data centre's power could swing by tens of megawatts almost instantly [@llama3-2024]. Meta called this an ongoing challenge as training grows [@llama3-2024].

## What it teaches

1. **Scale turns rare events into routine ones.** A part that fails once in years fails somewhere in the cluster every few hours [@derived].
2. **Recovery matters as much as prevention.** Fast checkpointing, fast restarts and automated diagnosis kept effective training time above 90% [@llama3-2024].
3. **The grid notices.** A training cluster is not a steady load; its power steps up and down in unison.

::: box connects Where this connects
- The [datacentre](#/chapters/datacentre) chapter covers checkpoints and power.
- The [distributed training](#/chapters/distributed-training) chapter explains why one GPU can stall the whole job.
- The [energy](#/chapters/energy) chapter discusses what the grid sees.
:::
