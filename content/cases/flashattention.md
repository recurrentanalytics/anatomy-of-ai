---
id: flashattention
title: "FlashAttention: more arithmetic, less time"
summary: An attention algorithm that does more arithmetic than the standard one and still runs several times faster. A clean experiment in why moving data, not arithmetic, sets the speed.
asOf: 2026-12
order: 4
chapters: [gpu, transformer, inference]
---

The GPU chapter claims that many operations are limited by memory traffic, not by arithmetic. That can sound like a technicality. This case is the experiment that made it impossible to ignore. In 2022, Dao and colleagues published a way to compute attention that does more arithmetic than the usual method, gives the same answer, and runs several times faster [@dao2022-flashattention].

## The problem

Attention compares every token with every earlier token. For a sequence of $N$ tokens, each head builds a score matrix of $N \times N$ numbers, applies a softmax to each row, and multiplies the result by the values [@vaswani2017].

The standard implementation does this in separate steps. It computes the scores and writes the whole matrix out to the GPU's main memory, the [[hbm|HBM]]. It reads it back to apply the softmax, writes the result out again, and reads it back once more to multiply by the values [@dao2022-flashattention]. For training, the matrix is also kept for the backward pass [@dao2022-flashattention]. Each of those trips moves $N^2$ numbers through the slowest memory on the chip.

The GPU has a much faster memory: the small on-chip SRAM inside each processor. On the A100 the paper used, each of 108 streaming multiprocessors has 192 KB of SRAM, which together run at about 19 TB/s, against 1.5 to 2.0 TB/s for HBM [@dao2022-flashattention]. The fast memory is roughly ten times quicker [@derived] but holds only about 20 MB in all, against 40 GB or more of HBM [@dao2022-flashattention].

## The idea

FlashAttention never writes the score matrix to HBM at all [@dao2022-flashattention]. It uses two established techniques.

- **Tiling.** It loads blocks of the keys and values into SRAM, then loops over blocks of queries, computing a block of scores at a time and folding it into the output [@dao2022-flashattention]. The softmax needs the whole row to normalise, so it keeps a running maximum and a running sum for each row and rescales as new blocks arrive [@dao2022-flashattention].
- **Recomputation.** Instead of storing the score matrix for the backward pass, it stores only the output and those two small statistics per row, and recomputes the scores block by block when gradients are needed [@dao2022-flashattention].

Everything happens in one GPU program, one kernel, so each input is read from HBM once per pass [@dao2022-flashattention].

::: box why Why recompute something you could store?
Recomputing means doing the arithmetic twice. That would be a bad trade if arithmetic were the bottleneck. It is not. Reading a stored $N \times N$ matrix back from HBM costs more time than recomputing it from the much smaller queries and keys that are already on the chip. The paper says exactly this: even with more FLOPs, recomputation speeds up the backward pass because it cuts HBM accesses [@dao2022-flashattention].
:::

## The experiment

The paper measured one attention layer of GPT-2 medium on an A100: sequence length 1,024, head dimension 64, 16 heads, batch 64, forward and backward together [@dao2022-flashattention].

| Measure | Standard attention | FlashAttention |
| --- | --- | --- |
| Arithmetic | 66.6 GFLOPs [@dao2022-flashattention] | 75.2 GFLOPs [@dao2022-flashattention] |
| HBM reads and writes | 40.3 GB [@dao2022-flashattention] | 4.4 GB [@dao2022-flashattention] |
| Runtime | 41.7 ms [@dao2022-flashattention] | 7.3 ms [@dao2022-flashattention] |

::: box calc Reading the table
- **Arithmetic:** $75.2 / 66.6 \approx 1.13$, so FlashAttention does about 13% *more* work [@derived].
- **Memory traffic:** $40.3 / 4.4 \approx 9.2$, so it moves about nine times less data [@derived].
- **Time:** $41.7 / 7.3 \approx 5.7$, so it runs nearly six times faster [@derived].

Now ask what limited the standard version. Moving 40.3 GB at the A100's 1.5 TB/s [@dao2022-flashattention] takes at least $40.3 / 1{,}500 \approx 27$ ms [@derived], about two thirds of its 41.7 ms runtime [@derived]. Most of its time was spent moving data.

The arithmetic intensity tells the same story. Standard attention did $66.6 / 40.3 \approx 1.7$ FLOPs per byte moved [@derived]; FlashAttention did $75.2 / 4.4 \approx 17$ [@derived]. Ten times more work per byte means the arithmetic units spend far less time idle.
:::

In whole training runs the gains were smaller, because attention is only part of the work. The paper reports a 3× end-to-end speedup for GPT-2 at sequence length 1K, and 15% for BERT-large at length 512 against the MLPerf 1.1 training record [@dao2022-flashattention]. On the attention computation alone, it reports up to 7.6× on GPT-2 [@dao2022-flashattention].

## Memory, and longer contexts

Because the score matrix is never stored, the extra memory FlashAttention needs grows linearly with sequence length, not with its square [@dao2022-flashattention]. The paper reports it as up to 20 times more memory efficient than exact attention baselines [@dao2022-flashattention]. That made longer training contexts practical: the paper showed the first transformers to do better than chance on a benchmark task with sequences of 16K tokens [@dao2022-flashattention].

::: box confusion "FlashAttention is a faster approximation of attention"
**The wrong idea:** FlashAttention gets its speed by computing something close to attention, the way many "efficient attention" methods do.

**What is actually going on:** it computes exact attention [@dao2022-flashattention]. The output is the same softmax of scores times values, up to the rounding of floating-point arithmetic. Many approximate methods cut the arithmetic to near-linear in sequence length but often failed to run faster in practice, because they ignored memory traffic [@dao2022-flashattention]. FlashAttention cut no arithmetic at all. It added some, and won by moving less data.

**A second trap:** "FlashAttention makes attention linear." Its memory is linear, but its arithmetic is still proportional to $N^2 d$ for head dimension $d$ [@dao2022-flashattention]. Doubling the context still roughly quadruples the attention work. The hard idea on [why long contexts are expensive](#/deep/attention-quadratic) works this through.
:::

::: deeper engineer
**How much traffic is unavoidable.** The paper proves that standard attention needs on the order of $Nd + N^2$ HBM accesses, and FlashAttention on the order of $N^2 d^2 / M$, where $M$ is the size of SRAM [@dao2022-flashattention]. The ratio is about $M / d^2$ [@derived]: a bigger on-chip memory or a smaller head dimension makes the saving larger. The paper also proves a lower bound showing no exact attention algorithm can do asymptotically better over a range of SRAM sizes [@dao2022-flashattention].

**Block size has a limit.** In the paper's tests, larger blocks meant fewer passes and less HBM traffic, and faster runs, until about 256, beyond which other costs such as arithmetic took over and larger blocks would not fit in SRAM anyway [@dao2022-flashattention].

**The H100 generation.** FlashAttention-3, written for the H100, reaches up to 740 TFLOPS in 16-bit arithmetic, about 75% of the chip's dense peak [@shah2024-fa3]. On that chip a new limit appears: the exponentials in the softmax run on special-function units with 3.9 TFLOPS against 989 TFLOPS for matrix multiplication [@shah2024-fa3], so overlapping them with the matrix work matters.
:::

::: deeper code
The heart of the method is the running softmax. This sketch processes one row of scores in blocks and gets the same answer as a softmax over the whole row.

```python cite=dao2022-flashattention
import numpy as np

def blocked_attention_row(q, K, V, block=128):
    m, l = -np.inf, 0.0                 # running max and running sum
    out = np.zeros(V.shape[1])
    for s in range(0, K.shape[0], block):
        scores = K[s:s+block] @ q / np.sqrt(q.size)
        m_new = max(m, scores.max())
        scale = np.exp(m - m_new)       # rescale what we had so far
        p = np.exp(scores - m_new)
        l = l * scale + p.sum()
        out = out * scale + p @ V[s:s+block]
        m = m_new
    return out / l
```

Only `m`, `l` and `out` survive between blocks: a few numbers per row instead of the whole row of scores.
:::

::: box connects Where this connects
- [The GPU](#/chapters/gpu): the memory hierarchy and the ridge point that explain the result.
- [Why chatbots wait on memory](#/deep/memory-bound): the same principle applied to generating tokens.
- [Why long contexts are expensive](#/deep/attention-quadratic): what FlashAttention does not fix.
:::
