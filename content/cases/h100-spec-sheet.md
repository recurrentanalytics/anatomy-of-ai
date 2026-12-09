---
id: h100-spec-sheet
title: "The H100: from the spec sheet to the training run"
summary: NVIDIA's product page gives the H100 a headline arithmetic rate. A real training run used a fraction of it. Follow the number down, step by step, and see where each part goes.
asOf: 2026-12
order: 5
chapters: [gpu, distributed-training, economics]
---

A chip's specification is the first number anyone quotes and the last one a real job reaches. This case follows one figure, the H100's arithmetic rate in BF16, from NVIDIA's product page down to what Meta's Llama 3 training run actually got out of each GPU. Each step down has a cause, and each cause is a lesson from one of the chapters.

## The sticker

By NVIDIA's specification, the H100 SXM has a BF16 tensor-core peak of 1,979 teraFLOP/s, marked "with sparsity" [@nvidia-h100-page]. The same table lists 80 GB of memory, 3.35 TB/s of memory bandwidth, up to 700 W, and NVLink at 900 GB/s [@nvidia-h100-page].

## Step 1: the footnote

The headline peak counts a feature that ordinary dense models do not use. The dense peak, for ordinary matrix multiplication in 16-bit arithmetic, is 989 teraFLOP/s [@shah2024-fa3], half the product page's figure [@derived]. Every comparison below uses the dense peak. It is the figure the Llama 3 paper measures its utilisation against: its reported 43% only makes sense against 989 [@derived].

## Step 2: the best a hand-tuned program can do

Even the dense peak assumes every arithmetic unit is busy every cycle with no waiting for data. FlashAttention-3, an attention program written specifically for the H100, reaches up to 740 teraFLOP/s in 16-bit arithmetic, about 75% of the dense peak [@shah2024-fa3]. That is a single, carefully tuned operation, measured on its own.

## Step 3: a whole model on thousands of GPUs

A training run is not one operation. It is many matrix multiplications of different shapes, plus attention, normalisation and other steps that do little arithmetic per byte, plus communication between GPUs and the gaps while pipeline stages wait for each other.

On 8,192 GPUs, Llama 3 405B reached 430 teraFLOP/s per GPU, and on 16,384 GPUs it reached 400 [@llama3-2024]. Meta attributed the drop to the smaller batch each data-parallel copy received when the cluster doubled and the global batch stayed the same [@llama3-2024].

## Step 4: time lost to failures

The figures above are rates while training is running. Over a 54-day period, the job was interrupted 466 times [@llama3-2024], and Meta reported more than 90% effective training time [@llama3-2024], the share of elapsed time spent on useful training.

::: box calc From the sticker to the delivered rate
Take the run on 16,384 GPUs [@llama3-2024].

- Sticker: 1,979 teraFLOP/s, with sparsity [@nvidia-h100-page].
- Dense peak: $1{,}979 / 2 \approx 989$ [@derived], the figure FlashAttention-3 uses [@shah2024-fa3].
- Achieved while running: 400 [@llama3-2024], so $400 / 989 \approx 40\%$ of the dense peak [@derived], within the 38% to 43% range the paper reports [@llama3-2024].
- After interruptions: if 90% of time is useful [@llama3-2024], about $0.9 \times 400 = 360$ on average [@derived].

So the average delivered rate is about $360 / 1{,}979 \approx 18\%$ of the sticker [@derived], and about $360 / 989 \approx 36\%$ of the dense peak [@derived]. Since the paper says more than 90%, treat 360 as a lower estimate [@derived].
:::

## What that rate means in tokens

Training a model with $N$ parameters costs about $6N$ FLOPs per token [@kaplan2020]. For Llama 3 405B that is $6 \times 405 \times 10^9 \approx 2.4 \times 10^{12}$ FLOPs per token [@derived].

::: box calc Tokens per GPU per second
At 400 teraFLOP/s [@llama3-2024], one GPU processes about $4 \times 10^{14} / 2.4 \times 10^{12} \approx 165$ training tokens per second [@derived]. Across 16,384 GPUs that is about 2.7 million tokens per second [@derived].

At that rate, the 15.6 trillion training tokens [@llama3-2024] take about $15.6 \times 10^{12} / 2.7 \times 10^6 \approx 5.8 \times 10^6$ seconds, about 67 days of pure running time [@derived]. This matches the earlier estimate from total compute in the foundations chapter, as it should: it is the same arithmetic in a different order [@derived].
:::

## The other half of the sheet: memory

The arithmetic peak gets the headlines, but for generating text, memory decides. Divide the dense peak by the bandwidth: $989 \times 10^{12} / 3.35 \times 10^{12} \approx 295$ FLOPs per byte [@derived]. Any operation doing fewer than about 295 operations for each byte it reads is limited by memory, not arithmetic [@derived].

Generating one token for one user does about two FLOPs per weight read from memory [@derived], so it sits at the far left of that line. For Llama 3 8B, reading 16 GB of weights at 3.35 TB/s takes at least 4.8 ms per token [@derived], however fast the arithmetic. The deep dive on [why chatbots wait on memory](#/deep/memory-bound) works this through.

::: box confusion "The spec sheet tells you how fast your job will run"
**The wrong idea:** a GPU rated at about 2,000 teraFLOP/s [@nvidia-h100-page], a peak figure, will train a model at about that rate, so the time to train is the total compute divided by the sticker number times the number of GPUs.

**What is actually going on:** the sticker figure is a sparse peak [@nvidia-h100-page], twice the dense peak [@derived]. A real dense training run reached about 40% of the dense peak while running [@llama3-2024] and lost some further time to failures [@llama3-2024]. Using the sticker would make the run look about five times shorter than it was [@derived].

**A second trap:** NVIDIA publishes two bandwidths for the same memory. The product page says 3.35 TB/s for the H100 SXM [@nvidia-h100-page], while the Hopper tuning guide says HBM3 supports "up to 3 TB/s" [@nvidia-hopper-tuning]. Both are specifications, not measurements. When a calculation depends on bandwidth, say which figure you used.
:::

::: box why Why is that share considered good?
Because the losses are structural. Some operations, such as normalisation and the exponentials in attention, do little arithmetic per byte or run on slower units: on the H100 the special-function units manage 3.9 teraFLOP/s against 989 for matrix multiplication [@shah2024-fa3]. Pipeline stages wait for each other, and GPUs wait for the network. For comparison, Megatron trained a trillion-parameter model at 52% of peak on 3,072 A100s [@narayanan2021-megatron], on a smaller cluster with fewer of the costs of scale.
:::

::: deeper engineer
**Why the batch per copy matters.** When Llama 3 doubled from 8,192 to 16,384 GPUs, it kept the batch at 16 million tokens, so each of the 128 data-parallel copies got 16 sequences instead of 32 [@llama3-2024]. With fewer micro-batches per step, the pipeline's idle bubble is a larger share of the step: the bubble scales as $(p-1)/m$ for $p$ stages and $m$ micro-batches [@narayanan2021-megatron]. That is one plausible reading of the drop from 430 to 400 [@derived]; the paper names the smaller batch as the cause without splitting it further [@llama3-2024].

**Temperature.** Llama 3's throughput varied by 1% to 2% over the day because of midday heat [@llama3-2024]. Small, but at this scale even a percent is many GPU-hours.

**Power.** The H100 is rated at up to 700 W [@nvidia-h100-page], and Llama 3's GPUs ran at a 700 W TDP [@llama3-2024]. The economics and energy chapters price that power.
:::

::: box connects Where this connects
- [The GPU](#/chapters/gpu): peaks, the ridge point and the memory hierarchy.
- [Distributed training](#/chapters/distributed-training): where the time between the dense peak and the achieved rate goes.
- [Llama 3's interruptions](#/cases/llama3-failures): effective training time in detail.
- [Economics](#/chapters/economics): why every point of utilisation is money.
:::
