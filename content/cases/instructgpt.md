---
id: instructgpt
title: "InstructGPT: a small model people preferred"
summary: OpenAI fine-tuned GPT-3 on human demonstrations and rankings, and people preferred a much smaller tuned model to the original giant. What that result does and does not mean.
asOf: 2026-12
order: 6
chapters: [post-training, evaluation]
---

Pre-training makes a model that continues text. It does not make a model that does what you ask. In 2022, Ouyang and colleagues at OpenAI described how they turned GPT-3 into InstructGPT, using human demonstrations and human rankings [@ouyang2022-instructgpt]. The recipe became the template for chat assistants, and its headline result is still one of the clearest demonstrations of what post-training does.

## The headline

People preferred the outputs of a 1.3 billion parameter InstructGPT model to those of the 175 billion parameter GPT-3, despite the tuned model having over 100 times fewer parameters [@ouyang2022-instructgpt]. At the same size, 175B InstructGPT's outputs were preferred to GPT-3's 85 ± 3% of the time, and to GPT-3 given carefully written few-shot prompts 71 ± 4% of the time [@ouyang2022-instructgpt].

::: box calc How much smaller
$175 / 1.3 \approx 135$ [@derived]. The smaller model needs about 135 times less arithmetic per generated token, since generation costs about $2N$ FLOPs per token for $N$ parameters [@kaplan2020]. Post-training was also cheap next to pre-training. The paper puts the 175B supervised model at 4.9 petaflop/s-days and the 175B PPO-ptx model at 60, against 3,640 for training GPT-3 [@ouyang2022-instructgpt]. Together that is $(4.9 + 60) / 3{,}640 \approx 1.8\%$ of the pre-training compute [@derived].
:::

## The recipe

The method has three steps [@ouyang2022-instructgpt]:

1. **Supervised fine-tuning.** Labelers wrote good responses to prompts, and GPT-3 was trained to imitate them. This used about 13,000 training prompts [@ouyang2022-instructgpt].
2. **A reward model.** For each prompt, labelers ranked between 4 and 9 of the model's responses [@ouyang2022-instructgpt]. A model was trained to give higher scores to preferred responses. This used about 33,000 prompts [@ouyang2022-instructgpt].
3. **Reinforcement learning.** The fine-tuned model generated responses to about 31,000 more prompts, the reward model scored them, and PPO updated the model towards higher scores [@ouyang2022-instructgpt], with a penalty for drifting too far from the supervised model [@ouyang2022-instructgpt].

All of this rested on about 40 contractors [@ouyang2022-instructgpt].

::: box calc Why rankings are efficient
A ranking of $K$ responses contains $K(K-1)/2$ pairwise comparisons [@derived]: 6 for a ranking of 4, and 36 for a ranking of 9 [@derived].

If each of the roughly 33,000 reward-model prompts [@ouyang2022-instructgpt] was ranked once [@assume], the comparisons number between $33{,}000 \times 6 \approx 200{,}000$ and $33{,}000 \times 36 \approx 1.2$ million [@derived]. One labeler's reading of a set of responses yields many comparisons.
:::

{{explorer preference}}

## How much do people agree?

A reward model learns from human judgments, so its ceiling is how consistent those judgments are. The paper measured this. Training labelers agreed with each other 72.6 ± 1.5% of the time, and held-out labelers, who produced no training data, 77.3 ± 1.3% [@ouyang2022-instructgpt].

The reward models matched that. When trained on some labelers and tested on others, they predicted the held-out group's preferences with 69.6 ± 0.9% accuracy, against 72.4 ± 0.4% on the labelers they were trained on [@ouyang2022-instructgpt].

::: box why Why a reward model that often disagrees is not a failure
When people themselves agree only about three times in four, there is no single right answer to learn for many comparisons. A reward model that predicts a new person's choice about 70% of the time [@ouyang2022-instructgpt] is close to the level at which people predict each other [@derived]. The leftover disagreement is real variety in taste, and the model averages over it.
:::

## What else changed

The paper reports gains beyond preference:

- On TruthfulQA, InstructGPT gave truthful and informative answers about twice as often as GPT-3 [@ouyang2022-instructgpt].
- On tasks where the answer should use only information in the input, such as summarisation, it made things up about half as often: 21% against 41% [@ouyang2022-instructgpt].
- When prompted to be respectful, it produced about 25% fewer toxic outputs [@ouyang2022-instructgpt].
- It did not significantly improve on two standard bias benchmarks [@ouyang2022-instructgpt].

## The alignment tax

Tuning for preference had a cost. Performance fell against GPT-3 on several public benchmarks, including SQuAD, DROP, HellaSwag and French-to-English translation [@ouyang2022-instructgpt]. The authors called this an "alignment tax" [@ouyang2022-instructgpt]. They reduced it by mixing in updates that keep the model good at predicting its original pre-training data, a variant they called PPO-ptx, without hurting the preference scores [@ouyang2022-instructgpt]. Even so, PPO-ptx still lagged GPT-3 on DROP, SQuADv2 and translation [@ouyang2022-instructgpt].

::: box confusion "The small tuned model is smarter than the big one"
**The wrong idea:** people preferred the 1.3B model to 175B GPT-3 [@ouyang2022-instructgpt], so post-training made a small model more capable than a large one.

**What is actually going on:** the comparison measured which outputs labelers preferred on prompts like those sent to OpenAI's API [@ouyang2022-instructgpt]. GPT-3 often failed at that task for a simple reason: it continued the text instead of following the instruction. Post-training fixed the behaviour. It did not add the knowledge of a model 135 times larger [@derived]. On some public benchmarks the tuned models got *worse* [@ouyang2022-instructgpt].

**A second trap:** "aligned" here has a narrow meaning. The authors say plainly that they aligned to the preferences of their labelers and researchers, not to any broader notion of human values [@ouyang2022-instructgpt].
:::

::: deeper engineer
**A small reward model.** The paper used 6B reward models for all its results, even for the 175B policy, because they saved compute and because 175B reward-model training could be unstable [@ouyang2022-instructgpt].

**The reward-model loss.** For a preferred response $y_w$ and a rejected one $y_l$, the loss is $-\log \sigma(r(x, y_w) - r(x, y_l))$ [@ouyang2022-instructgpt]. Only the difference in scores matters, so the reward's zero point is arbitrary.

**Overfitting that helped.** The supervised models overfit on validation loss after one epoch, yet training for 16 epochs improved both reward-model scores and human preference [@ouyang2022-instructgpt]. Loss on held-out text and usefulness to people are different measures.
:::

::: box history Before and after
Learning rewards from human comparisons was demonstrated in 2017 on Atari games and simulated robots, with feedback on less than 1% of the agent's interactions [@christiano2017-rlhf]. InstructGPT applied it to language models in 2022 [@ouyang2022-instructgpt]. DPO, in 2023, showed the same target could be reached without a separate reinforcement learning stage [@rafailov2023-dpo].
:::

::: box connects Where this connects
- [Post-training](#/chapters/post-training): the full method, the KL leash and DPO.
- [Evaluation](#/chapters/evaluation): why preference win rates and benchmarks can disagree.
:::
