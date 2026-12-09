---
id: distributed-training
title: Distributed training
number: 11
part: machine
asOf: 2026-12
summary: How one model is trained on thousands of GPUs at once. Four ways to split the work, what each one costs in memory and communication, and how real runs combine them.
---

The previous chapter built a cluster of thousands of GPUs. This chapter is about using it. A training step has to be divided among the GPUs so that each has a share of the work it can hold in memory, and so that the time spent exchanging data does not swamp the time spent computing.

There are four basic ways to divide the work. Real runs combine them, and the choice of combination is mostly decided by one fact from the last chapter: the links inside a server are far faster than the network between servers.

## Why one GPU is not enough

Two limits force a model onto many GPUs: memory and time.

::: box calc How many GPUs just to hold the model?
Training with mixed-precision Adam keeps about 16 bytes per parameter: the weights and gradients in 16-bit form, plus a 32-bit copy of the weights and two optimizer values [@rajbhandari2020-zero]. For a 405 billion parameter model [@llama3-2024] that is

$$
405 \times 10^9 \times 16 = 6.48 \times 10^{12} \text{ bytes} \approx 6{,}480 \text{ GB}
% [@derived]
$$

Each H100 in Llama 3's cluster had 80 GB of memory [@llama3-2024]. So the model state alone needs at least $6{,}480 / 80 = 81$ GPUs, before counting any activations [@derived].
:::

Time is the other limit. Llama 3 405B took about $3.8 \times 10^{25}$ FLOPs to train [@llama3-2024]. Even at a sustained 400 TFLOP/s, one GPU would need about $9.5 \times 10^{10}$ seconds, roughly three thousand years [@derived]. Only by running thousands of GPUs in parallel does the run finish in months.

## Data parallelism: copies of the model

The simplest split is [[data-parallelism|data parallelism]]. Every GPU holds a full copy of the model. Each takes a different slice of the batch, computes its own gradients, and then all the copies average their gradients so that every copy takes the same update and stays identical.

The averaging is an [[all-reduce]]: every GPU contributes its gradients and every GPU ends with the sum. A good all-reduce is done in two halves, a reduce-scatter followed by an all-gather, and each GPU sends and receives about twice the size of the gradients per step, however many GPUs there are [@rajbhandari2020-zero]. More precisely, the time of the ring-based version grows with $(d-1)/d$, where $d$ is the number of copies, which approaches a constant [@narayanan2021-megatron].

::: box calc The cost of averaging gradients
Take a model of 8 billion parameters [@llama3-2024] with gradients stored in 2 bytes each [@assume]. The gradients are $8 \times 10^9 \times 2 = 16$ GB [@derived]. An all-reduce moves about twice that per GPU, 32 GB [@derived].

At the 50 GB/s each GPU gets from the network [@derived], that takes about $32 / 50 = 0.64$ seconds every step [@derived]. Whether that matters depends on how long the computation takes. In practice, the exchange is started for each layer as soon as its gradients are ready, so most of it overlaps with the rest of the backward pass.
:::

Data parallelism scales well because the exchange happens once per step. Its weakness is memory: every GPU stores everything. For the 405B model it fails at once, since each GPU would need 6,480 GB [@derived].

### Sharding the copies

The fix is to stop storing the same thing many times. [[sharding|Sharding]], introduced as ZeRO, splits the optimizer state, the gradients and optionally the weights across the data-parallel copies, so each GPU keeps only its share and fetches the rest when it needs it [@rajbhandari2020-zero].

The ZeRO paper describes three stages, each adding to the last [@rajbhandari2020-zero]:

1. **Shard the optimizer state.** About four times less memory, with the same communication as plain data parallelism [@rajbhandari2020-zero].
2. **Also shard the gradients.** About eight times less memory, still with the same communication [@rajbhandari2020-zero].
3. **Also shard the weights.** Memory falls in proportion to the number of copies, but each GPU must now gather the weights of each layer before using it, in both the forward and the backward pass. Communication rises by half, to about three times the model's size per step [@rajbhandari2020-zero].

PyTorch's version of this is called fully sharded data parallelism, or FSDP. Llama 3 used it to shard optimizer state and gradients [@llama3-2024].

{{explorer parallel preset="zero"}}

## Tensor parallelism: splitting each layer

Sharding saves memory but not time per GPU: every GPU still computes every layer. [[tensor-parallelism|Tensor parallelism]] divides the work inside each layer. Each weight matrix is cut into pieces on different GPUs, and each GPU multiplies its piece.

Megatron-LM showed how to cut a transformer layer so that this needs little coordination. In the feed-forward block, the first matrix is split by columns and the second by rows. Each GPU can then apply the nonlinearity to its own part without waiting for the others, and the results are combined once at the end. Attention is split the same way, head by head. A whole layer then needs only two all-reduces in the forward pass and two in the backward pass [@shoeybi2019-megatron].

::: box calc How often tensor parallelism talks
Llama 3 405B has 126 layers [@llama3-2024]. With two all-reduces per layer forward and two backward [@shoeybi2019-megatron], one micro-batch needs $126 \times 4 = 504$ all-reduces among the tensor-parallel GPUs [@derived].

That is hundreds of exchanges for every micro-batch, each one waited on before the layer can continue. This is why tensor parallelism is kept within a server, on NVLink, which is about 18 times faster than the network per GPU [@derived].
:::

The Megatron team's own advice is to use tensor parallelism up to the number of GPUs in a server, and other methods across servers [@narayanan2021-megatron].

{{explorer parallel preset="wide"}}

## Pipeline parallelism: splitting the stack

[[pipeline-parallelism|Pipeline parallelism]] divides the model the other way: by layers. The first group of GPUs holds the first layers, the next group the next layers, and so on. Activations flow forward from stage to stage, and gradients flow back. Only the activations at the boundaries cross between stages, so this suits slower links between servers.

The problem is idleness. When a step starts, only the first stage has work. The last stage waits until the first input has passed through all the others, and at the end of the backward pass the order reverses. This idle time is the [[pipeline-bubble|pipeline bubble]].

To shrink it, the batch is cut into [[micro-batch|micro-batches]] that follow each other through the pipeline, so several stages are busy at once. With $p$ stages and $m$ micro-batches, the bubble as a share of useful time is

$$
\frac{p-1}{m}
% [@narayanan2021-megatron]
$$

so the number of micro-batches must be much larger than the number of stages [@narayanan2021-megatron]. A further trick, interleaving, gives each GPU several smaller stages that are not next to each other. With $v$ stages per GPU, the bubble shrinks by a factor of $v$, at the cost of more communication [@narayanan2021-megatron].

::: box calc The bubble in Llama 3's pipeline
On 8,192 GPUs Llama 3 used 16 pipeline stages and 64 data-parallel copies, with 32 sequences per copy in each batch [@llama3-2024]. If each micro-batch is one sequence [@assume], then $p = 16$ and $m = 32$. Without interleaving:

$$
\frac{16 - 1}{32} \approx 0.47
% [@derived]
$$

The GPUs would sit idle for nearly half as long as they work [@derived]. With four stages per GPU [@assume], the bubble falls to $0.47 / 4 \approx 0.12$ [@derived]. Llama 3 used an interleaved schedule [@llama3-2024], but the paper does not say how many stages each GPU ran.
:::

{{explorer parallel preset="bubble"}}

::: box confusion More GPUs can make each GPU less efficient
It seems natural that a run on twice the GPUs does the same work at the same efficiency, twice as fast. Often it does not.

Llama 3 kept the batch at 16M tokens when it doubled from 8,192 to 16,384 GPUs [@llama3-2024]. The number of data-parallel copies doubled from 64 to 128, so each copy got 16 sequences instead of 32 [@llama3-2024]. Fewer micro-batches means a larger pipeline bubble. Throughput per GPU fell from 430 to 400 TFLOP/s, and Meta attributed the drop to the smaller batch per copy [@llama3-2024].

The batch cannot simply grow to match, because very large batches stop improving the model as fast per token. Adding GPUs trades some efficiency for a shorter run.
:::

## Expert parallelism

A [[mixture-of-experts]] model has many feed-forward blocks, the experts, and sends each token to only a few of them. The experts can be spread across GPUs, which is expert parallelism. Each token must then travel to the GPUs holding its experts and come back. This is an all-to-all exchange, in which every GPU sends something to every other.

DeepSeek-V3 trained on 2,048 H800 GPUs, using 16-way pipeline parallelism, 64-way expert parallelism spread over 8 servers, and ZeRO-style sharding of the optimizer state across data-parallel copies, with no tensor parallelism at all [@deepseek-v3-2024]. Because the experts span servers, the all-to-all crosses the network, and DeepSeek reported that communication took about as long as computation, roughly 1 to 1 [@deepseek-v3-2024]. Their pipeline schedule, DualPipe, was designed to run the two at the same time so the communication is hidden [@deepseek-v3-2024].

## Putting it together

Real runs nest these methods, choosing which one gets the fastest links. Llama 3 used four kinds: tensor, context, pipeline and data parallelism, ordered by how much bandwidth each needs [@llama3-2024]. Context parallelism splits very long sequences across GPUs and was used only for the long-context stage of training [@llama3-2024].

- **Tensor parallelism**, innermost, within a server [@llama3-2024].
- **Context parallelism**, next, when sequences are long [@llama3-2024].
- **Pipeline parallelism**, across servers [@llama3-2024].
- **Data parallelism with sharding**, outermost, because it tolerates the most latency: weights can be fetched ahead of time and gradients reduced in the background [@llama3-2024].

{{explorer parallel}}

::: box calc Checking Llama 3's layout
On 8,192 GPUs Llama 3 used 8-way tensor, 16-way pipeline and 64-way data parallelism [@llama3-2024]: $8 \times 16 \times 64 = 8{,}192$ [@derived].

Each GPU holds a 1/128 slice of the model by tensor and pipeline splits, about $405 / 128 \approx 3.2$ billion parameters [@derived]. In 16-bit form those weights take about 6.3 GB [@derived]. With gradients and optimizer state sharded across the 64 copies, the model state per GPU is about 7 GB [@derived], leaving most of the 80 GB [@llama3-2024] for activations. Llama 3 trained 8K-token sequences without recomputing activations [@llama3-2024].

One batch of 16M tokens [@llama3-2024] costs about $6 \times 405 \times 10^9 \times 1.68 \times 10^7 \approx 4.1 \times 10^{19}$ FLOPs [@derived]. At 430 TFLOP/s on each of 8,192 GPUs [@llama3-2024], one step takes about 11.6 seconds [@derived].
:::

### Measuring how well it went

The standard measure is [[mfu|model FLOPs utilisation]]: the arithmetic the model needed, divided by what the GPUs could do at peak. It counts only the model's own operations, not recomputation or other overhead.

::: box calc Llama 3's utilisation
Llama 3 reported 430 TFLOP/s per GPU on 8,192 GPUs [@llama3-2024]. The H100's dense BF16 peak is 989 TFLOP/s [@shah2024-fa3]. So

$$
\frac{430}{989} \approx 0.43
% [@derived]
$$

which matches the 43% MFU in Llama 3's Table 4 [@llama3-2024]. More than half the arithmetic capacity goes unused, even in a carefully tuned run. For comparison, Megatron trained a trillion-parameter model at 52% of peak on 3,072 A100s [@narayanan2021-megatron].
:::

::: box confusion MFU is not how busy the GPUs look
A GPU's own monitoring can report it as busy nearly all the time while MFU is well under half. Being busy includes waiting on memory, running small inefficient operations, recomputing activations and moving data. MFU asks only how much of the peak was spent on the model's necessary arithmetic. It is the stricter, more honest measure, and the one to compare across runs.
:::

::: deeper engineer
**Choosing a layout.** Meta built a memory estimator and a performance projection tool to search parallelism configurations before running them [@llama3-2024]. The search balances four things. Memory per GPU sets a floor on how much model parallelism you need. The bubble pushes towards fewer pipeline stages or more micro-batches. Tensor-parallel all-reduces must stay on NVLink. And the global batch size, fixed by what trains well, caps how many data-parallel copies you can feed.

**Numerical traps.** Different layouts should give the same model, but rounding happens in different orders. Meta found and fixed numerical issues by comparing loss across layouts, and accumulated gradients in 32-bit numbers across micro-batches and while reduce-scattering them [@llama3-2024].

**Collective libraries.** The exchanges are run by a communication library, NVIDIA's NCCL in most stacks. Meta used its own fork, NCCLX, tuned for a network whose latency reached tens of microseconds [@llama3-2024].
:::

::: deeper code
Data parallelism in a few lines of PyTorch. Each process runs one GPU; after the backward pass, gradients are summed across all processes and divided by their number:

```python cite=assume
import torch
import torch.distributed as dist

dist.init_process_group("nccl")
world = dist.get_world_size()

for batch in my_shard_of_the_data:
    loss = model(batch).mean()
    loss.backward()
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= world
    opt.step()
    opt.zero_grad()
```

In practice `torch.nn.parallel.DistributedDataParallel` or FSDP does this for you, grouping gradients into buckets and starting each all-reduce while the backward pass is still running.
:::

::: box history From one server to thousands
Megatron-LM in 2019 trained an 8.3 billion parameter model on 512 GPUs, sustaining 15.1 PetaFLOPs with 76% scaling efficiency against one GPU [@shoeybi2019-megatron]. ZeRO, published in 2020, removed the memory redundancy of data parallelism [@rajbhandari2020-zero]. In 2021, combining tensor, pipeline and data parallelism trained a trillion-parameter model on 3,072 GPUs [@narayanan2021-megatron]. By 2024, Llama 3 used up to 16,384 GPUs with four kinds of parallelism [@llama3-2024].
:::

::: box why Why this matters
How a model is split determines whether a given cluster can train it at all, how long it takes, and how much of the hardware's cost is wasted. The 57% of arithmetic capacity that Llama 3 did not use [@derived] is money spent on chips and power that did no useful work. Much of the engineering effort in frontier training goes into these few percentage points.
:::

::: box connects Where this goes next
- The [inference](#/chapters/inference) chapter splits models across GPUs again, but for serving, where the trade-offs differ.
- The [economics](#/chapters/economics) chapter turns GPU hours and utilisation into cost.
- The [scaling laws](#/chapters/scaling-laws) chapter explains why the batch and model size are what they are.
:::

## What ages fastest

Parallelism methods and the software that implements them change quickly, and the best layout depends on the hardware generation {as of 2026-12}. Most labs publish little about their layouts; Llama 3 and DeepSeek-V3 are used here because they describe theirs in detail. The principles, matching each split to the speed of the links it uses, change slowly.
