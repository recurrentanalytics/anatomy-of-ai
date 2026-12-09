---
id: gpu
title: The GPU
number: 9
part: machine
asOf: 2026-12
summary: Why the chip that trains and runs language models looks the way it does. Thousands of parallel units, tensor cores for matrix multiplication, and a memory hierarchy whose speed, more often than arithmetic, sets the pace.
---

Part I described a language model as arithmetic: matrix multiplications, mostly, repeated billions of times. Part II is about the machines that do that arithmetic. It starts with the chip at the centre of it all, the [[gpu|GPU]].

The examples use NVIDIA's H100, the chip behind Llama 3's training [@llama3-2024] and much of the industry's infrastructure in recent years. The principles apply to other accelerators, including AMD's GPUs and Google's TPUs, with different numbers.

## Why a GPU?

A CPU is built to run one stream of instructions very fast, with complex machinery to predict branches and hide delays. A GPU is built to run many thousands of simple threads at once. Graphics needed this: every pixel on a screen can be computed independently. So does a neural network: every entry of a matrix product can be computed independently.

That independence is the whole story. A matrix multiply of two $4{,}096 \times 4{,}096$ matrices produces about 16.8 million output numbers [@derived], each a dot product that needs no other output. A chip with thousands of arithmetic units can compute thousands of them at the same moment.

## Inside the chip

An H100 is built from 132 [[streaming-multiprocessor|streaming multiprocessors]], or SMs [@shah2024-fa3]. Each SM is a self-contained processor with its own arithmetic units, its own registers and its own fast memory. Work is split into blocks of threads, and each block runs on one SM.

Threads run in groups of 32 called [[warp|warps]] [@shah2024-fa3]. All threads in a warp execute the same instruction at the same time on different data. If some threads in a warp need to take a different branch of an `if`, the warp runs both branches one after the other, so code that branches unpredictably wastes much of the chip. Neural networks rarely branch: they do the same arithmetic on every number, which suits warps perfectly.

### Tensor cores

Ordinary arithmetic units do one multiply-add at a time per thread. [[tensor-core|Tensor cores]] multiply small matrices in one step. On the H100 they deliver almost all of the chip's arithmetic. By its specification, the H100 SXM does 67 TFLOPS of ordinary FP32 arithmetic [@nvidia-h100-page], while its tensor cores do 989 TFLOPS of dense 16-bit matrix multiplication [@shah2024-fa3], about fifteen times more [@derived].

That is why the number formats in the foundations chapter matter so much. A model in BF16 or FP8 runs on the tensor cores. Anything that is not a matrix multiply runs on the slower ordinary units, and can become a bottleneck out of proportion to its arithmetic. On the H100, functions such as the exponential in softmax run at only 3.9 TFLOPS [@shah2024-fa3], about 250 times slower than matrix multiplication [@derived].

::: box confusion Peak FLOPS is not what you get
**The wrong idea:** an H100 does about 2,000 TFLOPS of BF16, as its product page claims, so a training run on it does about that much work per second [@nvidia-h100-page].

**What is actually going on:** the product page's BF16 figure of 1,979 TFLOPS is marked "with sparsity" [@nvidia-h100-page]. It assumes half the numbers in one matrix are zero in a particular pattern, which ordinary dense models do not satisfy. The dense peak is half of it, 989 TFLOPS [@shah2024-fa3]. Even that is a ceiling: Llama 3 405B's training reached 380 to 430 TFLOPS per GPU, a [[mfu|model FLOPs utilisation]] of 38% to 43% [@llama3-2024]. Always ask whether a peak figure is sparse or dense, which number format it assumes, and what real workloads achieve.
:::

## The memory hierarchy

Arithmetic is only useful if the numbers reach the arithmetic units. A GPU has several layers of memory, each smaller and faster than the one below:

| Level | Size on an H100 SXM | Speed |
| --- | --- | --- |
| Registers | 256 KiB per SM [@shah2024-fa3] | fastest |
| Shared memory | 228 KiB per SM [@shah2024-fa3] | 31 TB/s across the GPU [@shah2024-fa3] |
| L2 cache | 50 MiB [@shah2024-fa3] | 12 TB/s [@shah2024-fa3] |
| HBM | 80 GiB [@shah2024-fa3] | 3.35 TB/s [@shah2024-fa3] |

[[hbm|HBM]], high-bandwidth memory, is where the model's weights, activations and caches live. It is stacked next to the chip in the same package, and it is fast by any normal standard. But the arithmetic units are faster still. [[shared-memory|Shared memory]] is the fast scratchpad on each SM that a program manages directly.

::: box calc How small the fast memory is
All the shared memory on the chip together is $132 \times 228 \approx 30{,}100$ KiB, about 29 MiB [@derived]. HBM holds 80 GiB [@shah2024-fa3], roughly 2,800 times more [@derived].

Shared memory streams at about 31 TB/s across the chip [@shah2024-fa3], about nine times HBM's 3.35 TB/s [@derived]. The art of writing fast GPU code is keeping data in the small fast memory as long as possible, so that each byte fetched from HBM is used many times.
:::

NVIDIA's own figures for HBM bandwidth vary by document: the product page's specification gives 3.35 TB/s for the H100 SXM [@nvidia-h100-page], while the Hopper tuning guide, also a specification, says HBM3 supports "up to 3 TB/s" [@nvidia-hopper-tuning]. Different variants of the chip and different dates of writing give different numbers, which is a reason to name the exact product when quoting one.

## The roofline

Every operation needs some arithmetic and some memory traffic. Its [[arithmetic-intensity|arithmetic intensity]] is the ratio: operations per byte moved [@dao2022-flashattention]. Compare it with the chip's own ratio of arithmetic speed to memory speed, and you know which one will hold the operation back. This is the [[roofline|roofline model]].

::: box calc The H100's ridge point
Dense BF16 peak is 989 TFLOPS [@shah2024-fa3] and HBM bandwidth, by its specification, is 3.35 TB/s [@nvidia-h100-page]. The ratio is $989 / 3.35 \approx 295$ FLOPs per byte [@derived].

An operation that does fewer than 295 operations for each byte it moves is [[memory-bound]]: the arithmetic units sit idle waiting for data [@derived]. One that does more is compute-bound [@derived]. The point where the two limits meet is the ridge point.
:::

{{explorer roofline}}

{{explorer roofline preset="decode"}}

::: box calc Two matrix multiplies, very different fates
A square multiply of two $4{,}096 \times 4{,}096$ BF16 matrices does $2 \times 4{,}096^3 \approx 1.37 \times 10^{11}$ operations [@derived]. It reads two matrices and writes one, $3 \times 4{,}096^2 \times 2 \approx 101$ MB [@derived]. Intensity: about 1,365 FLOPs per byte [@derived], far right of the ridge. At peak it takes about 0.14 ms [@derived].

Now multiply a single row by the same weight matrix, as when generating one token for one user. That does $2 \times 4{,}096^2 \approx 3.4 \times 10^{7}$ operations and must still read the whole $4{,}096 \times 4{,}096$ matrix, about 34 MB [@derived]. Intensity: about one FLOP per byte [@derived]. Reading 34 MB at 3.35 TB/s takes about 10 µs; the arithmetic alone would take 0.03 µs [@derived]. The chip spends over 99% of the time waiting [@derived].
:::

This is the single most important fact about running language models. Training processes thousands of tokens per weight matrix, so it is compute-bound. Generating text for one user processes one token at a time, so it is memory-bound, and its speed is set by how fast the weights can be read. The inference chapter is built on this.

{{explorer roofline preset="batch"}}

::: box confusion A faster chip does not always make a model faster
**The wrong idea:** a chip with twice the TFLOPS will generate text twice as fast.

**What is actually going on:** for memory-bound work, such as generating tokens for a few users, speed depends on memory bandwidth, not arithmetic. Doubling the TFLOPS while keeping the bandwidth leaves generation speed almost unchanged. For compute-bound work, such as training, the reverse holds. Which number matters depends on the workload, so a single "speed" figure for a chip is meaningless without knowing what it will run.
:::

## Kernels and fusion

A GPU program is a sequence of [[kernel|kernels]], functions that run across thousands of threads. A naive transformer layer launches many: a matrix multiply, then a normalisation, then an activation, then an addition. Each reads its input from HBM and writes its output back.

Most of those steps, the normalisations, activations and additions, are elementwise or reductions, and are memory-bound [@dao2022-flashattention]. The cure is [[kernel-fusion|kernel fusion]]: do several of them in one kernel, so the data is loaded once and stays in registers or shared memory between steps [@dao2022-flashattention].

{{explorer roofline preset="elementwise"}}

FlashAttention applied this idea to attention [@dao2022-flashattention]. Standard attention writes the full matrix of scores to HBM, reads it back for the softmax, writes the probabilities, and reads them again to multiply by the values. FlashAttention instead loads blocks of queries, keys and values into shared memory, computes the softmax piece by piece, and never stores the full score matrix in HBM [@dao2022-flashattention]. The result is exact, not an approximation, and much faster, because it moves far less data. Its third version reaches up to 740 TFLOPS on an H100 in 16-bit arithmetic, about 75% of the dense peak [@shah2024-fa3].

::: deeper engineer
**Tiling a matrix multiply.** To multiply large matrices, each block of threads computes one tile of the output, say $128 \times 128$ [@assume]. It loads a strip of $A$ and a strip of $B$ into shared memory piece by piece, multiplies them on the tensor cores, and accumulates. Each number loaded from HBM is reused across a whole tile row or column, which is what lifts a large matrix multiply's intensity close to the ideal [@derived].

**Asynchrony on Hopper.** The H100 adds a Tensor Memory Accelerator, a unit that copies data between HBM and shared memory without occupying threads [@nvidia-hopper-tuning]. Its tensor cores can also run asynchronously, reading directly from shared memory [@shah2024-fa3]. Fast kernels overlap loading the next tile with computing the current one, so the memory and arithmetic units are busy at the same time.

**Occupancy and latency.** A memory read from HBM takes hundreds of clock cycles. GPUs hide this by keeping many warps resident on each SM: when one waits for memory, another runs. Code that uses too many registers or too much shared memory per block leaves room for fewer warps, and the latency shows through.

**Why the non-matmul work matters.** In FlashAttention-3's analysis of the H100, attention's exponentials have so much lower throughput than its matrix multiplies that they can take half as many cycles as the matmuls, despite being 512 times fewer operations [@shah2024-fa3]. Their solution overlaps the softmax of one group of warps with the matrix multiply of another [@shah2024-fa3].
:::

::: deeper code
The simplest possible CUDA kernel, adding two arrays. Each thread handles one element:

```cuda cite=assume
__global__ void add(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // this thread's element
    if (i < n) out[i] = x[i] + y[i];                  // one add, three memory accesses
}

// launch enough blocks of 256 threads to cover n elements
add<<<(n + 255) / 256, 256>>>(x, y, out, n);
```

It performs one operation for every 12 bytes moved, so it is hopelessly memory-bound [@derived]. That is not a flaw in the code: no kernel can make an addition faster than the memory can deliver its inputs. The only cure is to fuse it with other work so the inputs are already on chip.

In practice, few people write CUDA by hand for models. Libraries supply tuned matrix multiplies, and compilers such as the one in PyTorch's `torch.compile` fuse elementwise steps automatically.
:::

::: box history From pixels to models
GPUs were built for graphics, where every pixel can be shaded in parallel. Researchers began using them for general computation, and NVIDIA's CUDA platform made that practical by letting ordinary programs run on the graphics chip. Deep learning took off partly because GPUs made training large networks feasible. Tensor cores, units dedicated to small matrix multiplies, were added in later generations, and each generation since has shifted more of the chip towards low-precision matrix arithmetic {as of 2026-12}.
:::

::: box why Why this matters
The shape of the GPU explains a great deal that otherwise looks arbitrary: why models use low-precision numbers, why serving one user is slow and serving many is cheap, why attention needed a special algorithm, why chips are judged by memory bandwidth as well as FLOPS. And because GPUs are expensive and scarce, their utilisation drives the economics in Part III.
:::

::: box connects Where this goes next
- The [datacentre](#/chapters/datacentre) chapter puts thousands of these chips together, with power and cooling.
- The [distributed training](#/chapters/distributed-training) chapter splits one model across many GPUs.
- The [inference](#/chapters/inference) chapter builds on the memory-bound decode step.
:::

## What ages fastest

Chip specifications change with every generation, roughly every year or two, and vendors' headline figures change basis as they go: sparse or dense, which number format, which variant {as of 2026-12}. The H100 figures here are for one specific product. The roofline, the memory hierarchy and the gap between peak and achieved performance are durable.
