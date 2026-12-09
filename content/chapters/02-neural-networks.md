---
id: neural-networks
title: Neural networks without hand-waving
number: 2
part: model
asOf: 2026-12
summary: A neural network is arithmetic with adjustable numbers. This chapter builds one from a single neuron, shows exactly why it needs a bend in the middle, and lets you watch a small one learn.
---

People describe neural networks with words borrowed from biology: neurons, layers, learning. The words are useful, but they hide how simple the parts are. A neural network is a function. It takes numbers in and gives numbers out. Inside it are many adjustable numbers, the [[parameter|parameters]], and the way it turns inputs into outputs depends entirely on their values. Training is the search for values that make the outputs useful.

This chapter builds a network from its smallest part. By the end you should be able to count the parameters of any simple network by hand and explain why it can learn shapes that no straight line can draw.

## One neuron

A neuron does three things. It multiplies each input by a weight. It adds the results together with one extra number, the bias. Then it passes the total through a simple function called an activation.

::: box calc One neuron by hand
Take two inputs, $1$ and $2$, weights $0.5$ and $-1$, and a bias of $0.3$ [@assume].

The weighted sum is $1 \times 0.5 + 2 \times (-1) + 0.3 = -1.2$ [@derived].

With the activation called ReLU, which keeps positive numbers and turns negative ones into zero, the output is $0$ [@derived]. With the sigmoid activation, $1 / (1 + e^{1.2})$, the output is about $0.231$ [@derived].
:::

The weighted sum is a [[dot-product|dot product]] of the inputs with the weights, as in the chapter on foundations. A neuron with a large output is one whose weights line up with the pattern in its input. You can think of each neuron as a detector for one pattern, tuned by its weights.

## Why the bend matters

Why have an activation at all? Because without it, stacking neurons achieves nothing.

A layer without an activation multiplies its input by a matrix. A second layer multiplies again. But multiplying by one matrix and then another is the same as multiplying once by their product. Two linear layers collapse into one.

::: box calc Two layers that collapse
In one dimension, let the first layer multiply by $2$ and the second by $3$ [@assume]. The pair computes $3 \times (2x) = 6x$, which a single layer multiplying by $6$ does just as well [@derived]. The same holds for matrices: $W_2 (W_1 x) = (W_2 W_1) x$, and $W_2 W_1$ is just another matrix [@derived].
:::

So a network without activations, however deep, can only compute a linear function. For classification, that means it can only separate classes with a straight line, or a flat plane in more dimensions. The activation adds a bend. Stack bends and you can approximate curves of any shape.

Here is the classic test. Points in opposite corners belong to the same class, the pattern called XOR. No single straight line separates the two classes. Train the small network below and watch it succeed, then switch to the preset that removes the activation.

{{explorer tiny-network}}

{{explorer tiny-network preset="linear-fails"}}

::: box confusion A network without an activation is not a weaker network
**The wrong idea:** removing activation functions makes a network simpler but still able to learn the same things more slowly.

**What is actually going on:** without activations, every network is exactly equivalent to a single linear layer, as the calculation above shows. No amount of width, depth or training changes that. The bend is not a detail; it is the source of all the extra power.
:::

## Layers are matrix multiplications

Put many neurons side by side, all reading the same inputs, and you have a layer. Their weights stack into a [[matrix]]: one row per neuron, one column per input. Running the layer means one matrix product, then the activation applied to each output. Stack layers and you have a network, each layer reading the outputs of the one before.

The [[layer]] that read 2 inputs into 8 neurons in the explorer above has a $8 \times 2$ weight matrix and 8 biases [@derived].

::: box calc Counting parameters
A layer with $n_\text{in}$ inputs and $n_\text{out}$ neurons has $n_\text{in} \times n_\text{out}$ weights and $n_\text{out}$ biases [@derived].

The default network in the explorer goes from 2 inputs to 8 hidden neurons to 1 output [@assume]. Its first layer has $2 \times 8 + 8 = 24$ parameters, its second $8 \times 1 + 1 = 9$, so $33$ in all [@derived].

The same rule scales up. One feed-forward block of Llama 3 8B has three matrices of $4096 \times 14336$, about 176 million weights, and the model has 32 such blocks [@llama3-2024]. That is the calculation from chapter 1, and it uses nothing beyond this box.
:::

::: deeper engineer
**Batches as matrices.** For a batch of $B$ inputs stacked as the rows of a matrix $X$ ($B \times n_\text{in}$), a layer computes $H = \sigma(XW + b)$, where $W$ is $n_\text{in} \times n_\text{out}$ and $\sigma$ is applied entry by entry [@derived]. The cost is the matrix product, about $2 B \, n_\text{in} \, n_\text{out}$ FLOPs [@derived]. Processing many examples at once turns a stack of matrix-vector products into one matrix-matrix product, which hardware runs far more efficiently, for the reason given in the foundations chapter.

**Initialisation.** Weights start random, and their scale matters. If each layer multiplies the size of its signal by a little more than one, the signal explodes after many layers; a little less, and it vanishes. For ReLU networks, He and colleagues showed that drawing weights from a zero-mean Gaussian with standard deviation $\sqrt{2 / n_\text{in}}$, with biases at zero, keeps the signal size stable with depth [@he2015-init]. The explorer uses exactly this rule [@he2015-init].

**Normalisation.** Deep networks also rescale the vector between layers so its size stays in a fixed range. DeepSeek-V3, for example, uses RMSNorm in its layers (Figure 2) [@deepseek-v3-2024]. RMSNorm divides a vector by the root mean square of its entries and multiplies by learned gains, skipping the mean subtraction of the older LayerNorm to save computation [@zhang2019-rmsnorm].
:::

::: deeper code
```python cite=assume
import torch.nn as nn

net = nn.Sequential(
    nn.Linear(2, 8),   # 2 * 8 weights + 8 biases
    nn.ReLU(),
    nn.Linear(8, 1),   # 8 weights + 1 bias
)
sum(p.numel() for p in net.parameters())   # 33
```

Three lines define the network. What they hide: `nn.Linear` chooses an initialisation for you, the parameters live in FP32 on the CPU until moved, and the output is a raw score that a loss function will pass through a sigmoid. Each of those defaults is a decision that large-model code makes explicitly.
:::

## Activation functions in practice

Early networks used smooth S-shaped activations such as the sigmoid and tanh. Modern networks mostly use ReLU or its smooth relatives. ReLU is cheap and its slope is exactly one for every positive input, which helps gradients flow through many layers.

Transformers use smooth variants. GELU multiplies its input by the probability that a standard Gaussian variable is smaller than it, $x \Phi(x)$ [@hendrycks2016-gelu]. Llama 3 uses SwiGLU [@llama3-2024], in which one branch of the feed-forward block decides how much of another branch to let through, at the cost of a third weight matrix [@shazeer2020-glu]. The choice changes quality by modest amounts. Every one of them supplies the essential ingredient: a bend.

## Width, depth and what a network learns

What does a trained network contain? Each neuron in the first layer detects a simple pattern in the raw input. Neurons in later layers combine those detections into more complex ones. In an image network the first layer finds edges and later layers find textures, parts and objects. In a language model, the patterns are harder to name, and the chapter on interpretability looks at how researchers find them.

Width and depth both add capacity, but differently. A wider layer can detect more patterns at once. A deeper network can build patterns out of patterns. Try the two spiral presets: two neurons cannot wrap a boundary around the spirals at all, while three layers of sixteen can.

{{explorer tiny-network preset="too-small"}}

{{explorer tiny-network preset="deep-spiral"}}

::: box why Why this matters for language models
A language model is this same machine at enormous scale. Its inputs are token vectors, not points on a plane, and its output is a score for every token in the vocabulary, not one class. But every layer is still matrix products and bends, every parameter is still a number adjusted by training, and its capacity still grows with width and depth. The chapter on scaling laws measures exactly how.
:::

::: box confusion Artificial neurons are not models of brain cells
**The wrong idea:** a neural network works like a brain, so a bigger network is a bigger brain.

**What is actually going on:** the name is historical. An artificial neuron is a weighted sum followed by a simple function. Real neurons have complex shapes, spike in time, and are connected and modulated in ways that no standard network copies. Networks are useful because their arithmetic suits computers and because gradients can train them, not because they resemble biology. Arguments of the form "brains do X, so networks must do X" need evidence of their own.
:::

::: box connects Where this goes next
- The next chapter, [training](#/chapters/training), shows how the weights are found: loss, gradients and backpropagation.
- The [transformer](#/chapters/transformer) chapter adds the one ingredient plain networks lack: a way for tokens to share information.
- The [GPU](#/chapters/gpu) chapter shows why layers built from matrix products run so well on GPUs.
:::

## What ages fastest

The ideas in this chapter are decades old and stable. What changes is the choice of details: which activation is in fashion, how layers are normalised, how weights are initialised for very deep models. The atlas names the choices of specific models, like Llama 3's SwiGLU, with the model's own date attached.
