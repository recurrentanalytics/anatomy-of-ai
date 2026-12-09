---
id: post-training
title: Post-training
number: 7
part: model
asOf: 2026-12
summary: How a model that predicts internet text becomes an assistant that answers questions. Supervised fine-tuning, preference learning, RLHF and DPO, and reinforcement learning on problems with checkable answers.
---

A freshly pre-trained model is not an assistant. It continues text. Give it a question and it may answer, or it may continue with more questions, as if it were completing a list of exam questions it found online. It has learned an enormous amount about language and the world, but not what you want it to do with it.

Post-training closes that gap. It is a much smaller amount of training, applied after pre-training, that shapes the model's behaviour: follow instructions, answer helpfully, decline some requests, reason step by step. Llama 3's paper uses the term for any training outside pre-training [@llama3-2024].

## Stage one: show it what you want

The simplest method is [[sft|supervised fine-tuning]]. Collect examples of prompts paired with good responses, and continue training on them with the same next-token loss as pre-training. The model learns the format and style of an assistant from examples of one.

Two details matter. First, the loss is usually computed only on the response tokens, not the prompt, because the goal is to learn to answer, not to write prompts. Llama 3 masks the prompt tokens in exactly this way [@llama3-2024]. Second, conversations need structure. Chat models use special tokens that mark where each turn starts and who is speaking; Llama 3 has header and end-of-turn tokens for this [@llama3-2024]. The "chat model" you talk to is the same network as the base model, fine-tuned to expect and produce this format.

In the InstructGPT work, the supervised stage used about 13,000 training prompts with responses written by a team of about 40 contractors [@ouyang2022-instructgpt]. That is tiny next to trillions of pre-training tokens. Post-training changes behaviour quickly because the knowledge is already in the model; it only has to learn how to use it.

## Stage two: learn what people prefer

Writing ideal responses is slow and hard. Comparing two responses and saying which is better is much quicker, and it works even when no one could write the perfect answer themselves. So the next stage learns from preferences.

The method that made this practical for language models is [[rlhf|reinforcement learning from human feedback]], building on earlier work that learned rewards from human comparisons of agents' behaviour [@christiano2017-rlhf]. The InstructGPT paper described three steps [@ouyang2022-instructgpt]:

1. **Supervised fine-tuning** on demonstrations, as above.
2. **A [[reward-model|reward model]].** Show people several responses to the same prompt and have them rank them. Train a model to give the preferred response a higher score.
3. **Reinforcement learning.** Generate responses, score them with the reward model, and adjust the language model to raise its scores, using an algorithm called PPO [@schulman2017-ppo].

::: box calc How a reward model learns from one comparison
The reward model gives each response a score. The loss for one comparison is $-\log \sigma(r_\text{preferred} - r_\text{rejected})$, where $\sigma$ is the sigmoid function [@ouyang2022-instructgpt].

If the preferred response scores 1 higher than the rejected one, $\sigma(1) \approx 0.73$: the model gives 73% probability to the human's choice, and the loss is $-\ln 0.73 \approx 0.31$ [@derived]. If it scores them equally, $\sigma(0) = 0.5$ and the loss is $\ln 2 \approx 0.69$ [@derived]. Training pushes the scores apart in the direction people chose.

Labelers in InstructGPT ranked between 4 and 9 responses at a time [@ouyang2022-instructgpt]. A ranking of 9 contains $\binom{9}{2} = 36$ pairwise comparisons [@derived], which is why ranking is more efficient than asking for one comparison at a time.
:::

The result was striking. People preferred the answers of a 1.3-billion-parameter InstructGPT model to those of the 175-billion-parameter GPT-3 it was built from, a model about $175 / 1.3 \approx 135$ times larger [@derived], despite the same architecture [@ouyang2022-instructgpt]. Behaviour, not size, was the bottleneck for usefulness.

### The leash

There is a danger in step three. The reward model is only an approximation of what people want, learned from a limited number of comparisons. Push hard enough against any approximation and the model will find its flaws: responses that score well without being good. This is [[reward-hacking|reward hacking]].

The standard defence is a penalty for moving too far from the starting model. InstructGPT added a per-token penalty based on the [[kl-divergence|KL divergence]] from the supervised model, scaled by a coefficient $\beta$ [@ouyang2022-instructgpt]. The objective becomes: maximise reward, minus $\beta$ times how far you have drifted.

This objective has an exact solution. The best policy takes the starting model's probabilities and reweights each response by $e^{r / \beta}$ [@rafailov2023-dpo]:

$$
\pi^*(y) \propto \pi_\text{ref}(y) \, e^{\,r(y) / \beta} % [@rafailov2023-dpo]
$$

The explorer applies this formula to a toy case, a model choosing among six whole answers, so you can watch the trade-off directly. The reward model in it overrates one answer. Lower the penalty and see what happens.

{{explorer preference}}

{{explorer preference preset="weak"}}

::: box calc The leash in numbers
Suppose a model gives two answers equal probability, 0.5 each, and a reward model scores them 1 and 0 [@assume]. With $\beta = 0.5$, the weights become $0.5\,e^{2}$ and $0.5\,e^{0}$, that is $3.69$ and $0.5$ [@derived]. Normalised, the better answer now gets $3.69 / 4.19 \approx 0.88$ [@derived].

The distance moved is $0.88 \ln(0.88 / 0.5) + 0.12 \ln(0.12 / 0.5) \approx 0.50 - 0.17 = 0.33$ nats [@derived]. Halve $\beta$ and the better answer's share rises to about $0.98$ [@derived]: a weaker leash, a bigger move, and more trust placed in the reward model.
:::

::: box confusion The reward model is not human values
**The wrong idea:** RLHF teaches a model human values.

**What is actually going on:** it teaches a model to produce responses that a particular reward model scores highly, and that reward model was trained on the judgements of particular people following particular instructions. The InstructGPT authors say plainly that they aligned to the preferences of their labelers and researchers, not to any broader notion of human values [@ouyang2022-instructgpt]. Whose preferences, written down how, is a design decision with consequences, and the governance chapter returns to it.
:::

## DPO: skipping the reward model

Reinforcement learning is complicated to run: sampling from the model during training, a separate reward model, and an algorithm sensitive to its settings. Rafailov and colleagues noticed that the exact solution above can be turned around [@rafailov2023-dpo]. If the best policy is the starting policy reweighted by the reward, then the reward can be written in terms of the policies:

$$
r(y) = \beta \log \frac{\pi^*(y)}{\pi_\text{ref}(y)} + \text{const} % [@rafailov2023-dpo]
$$

Put that into the reward model's comparison loss, and the constant cancels. The result is a loss that trains the language model directly on preference pairs, with no separate reward model and no sampling during training [@rafailov2023-dpo]. This is [[dpo|direct preference optimisation]].

Llama 3 used it. Each of its post-training rounds was supervised fine-tuning followed by DPO, with $\beta = 0.1$ [@llama3-2024]. The team also tried PPO but found DPO needed less compute for large models and performed better, especially at following precise instructions [@llama3-2024]. They ran six such rounds, collecting new preference data with the best model so far each time [@llama3-2024].

::: deeper engineer
**The DPO loss.** For a prompt with a preferred response $y_w$ and a rejected one $y_l$:

$$
\mathcal{L} = -\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w)}{\pi_\text{ref}(y_w)} - \beta \log \frac{\pi_\theta(y_l)}{\pi_\text{ref}(y_l)}\right) % [@rafailov2023-dpo]
$$

Each log-probability is a sum over the response's tokens, so computing it needs only a forward pass of the model being trained and of a frozen copy of the starting model. It is the reward-model loss with the reward replaced by $\beta$ times a log-ratio.

**Rejection sampling.** Llama 3 also used its reward model another way: generate several responses to each prompt, keep the best-scoring, and add it to the supervised data [@llama3-2024]. This turns a reward model into a source of better demonstrations without reinforcement learning at all.

**Off-policy drift.** DPO trains on responses that were generated earlier, perhaps by a different model. The further the current model is from the one that produced the data, the less the data says about its own mistakes. Llama 3 mostly used preference data collected with the best models from its previous rounds, so the data matched the model being trained [@llama3-2024].

**AI feedback.** Comparisons need not come from people. In Constitutional AI, a model critiques and revises its own responses against a written list of principles, and a model also judges which of two responses is better for the reinforcement stage: reinforcement learning from AI feedback [@bai2022-cai].
:::

## Reasoning: rewards you can check

Preference learning has a weakness: the reward is a learned guess. For some tasks there is a better signal. A maths problem with a known answer, or code with tests, can be checked automatically. The reward is simply right or wrong.

DeepSeek-R1-Zero was trained this way, with reinforcement learning applied directly to a pre-trained base model, without supervised fine-tuning first [@deepseek-r1-2025]. Its rewards were rule-based: one for a correct final answer and one for using the required format, with no learned reward model for reasoning, because the team found learned reward models susceptible to reward hacking [@deepseek-r1-2025]. The only instruction about how to reason was a template asking for reasoning before the answer [@deepseek-r1-2025].

Over training, its average first-try accuracy on the AIME 2024 mathematics competition rose from 15.6% to 77.9% [@deepseek-r1-2025]. And its responses grew longer as it learned: the model discovered on its own that spending more tokens on a problem, checking and revisiting its steps, earned more reward [@deepseek-r1-2025]. The paper reports intermediate outputs in which the model stops and re-examines its approach mid-answer [@deepseek-r1-2025].

::: box calc What one training question costs
DeepSeek-R1-Zero sampled 16 responses per question, each allowed up to 32,768 tokens [@deepseek-r1-2025]. At most that is $16 \times 32{,}768 = 524{,}288$ generated tokens for a single question in a single step [@derived].

Generating tokens is the slow, memory-bound part of running a model, as the inference chapter shows. Reinforcement learning on reasoning spends much of its compute on inference, not on gradient updates, which changes what hardware and software it needs.
:::

::: box confusion Post-training does not add most of the knowledge
**The wrong idea:** a chat model knows things because it was taught them in post-training.

**What is actually going on:** nearly all of what a model knows comes from pre-training on trillions of tokens. Post-training uses far less data, thousands to millions of examples, and mostly changes how the model uses what it knows: what format it answers in, when it declines, how carefully it reasons. It can also cost some capability: InstructGPT saw small drops on some standard benchmarks, which the authors called an alignment tax [@ouyang2022-instructgpt]. Reinforcement learning on checkable problems can teach genuinely new skills, such as longer and more careful reasoning [@deepseek-r1-2025], but it builds on what pre-training provided.
:::

::: deeper code
A minimal DPO loss in PyTorch, given summed log-probabilities of each response under the model being trained and under the frozen starting model:

```python cite=rafailov2023-dpo
import torch.nn.functional as F

def dpo_loss(logp_w, logp_l, ref_logp_w, ref_logp_l, beta=0.1):
    # logp_*: sum of token log-probs of the chosen (w) and rejected (l)
    # responses under the trained model; ref_*: under the frozen copy
    margin = beta * ((logp_w - ref_logp_w) - (logp_l - ref_logp_l))
    return -F.logsigmoid(margin).mean()
```

The default $\beta$ matches the value Llama 3 reports [@llama3-2024]. Everything difficult is outside this function: collecting good preference pairs, choosing which model generates them, masking prompt and formatting tokens, and deciding when to stop.
:::

::: box history From robots to chat
Learning a reward from human comparisons was demonstrated in 2017 on Atari games and simulated robots, with people giving feedback on less than 1% of the agent's interactions [@christiano2017-rlhf]. InstructGPT applied it to language models in 2022 [@ouyang2022-instructgpt]. DPO, in 2023, showed the same target could be reached without reinforcement learning [@rafailov2023-dpo]. In 2025, DeepSeek-R1 showed that reinforcement learning with automatically checked rewards could teach long, careful reasoning [@deepseek-r1-2025]. Post-training recipes have since grown into multi-stage pipelines that mix all of these {as of 2026-12}.
:::

::: box why Why this matters
Post-training is where a model's personality, refusals, honesty and reasoning habits are set. It is cheap compared with pre-training, so it is where most of the iteration happens, and where decisions about what a model should and should not do are put into practice. When two products are built on similar base models, post-training is much of what makes them different.
:::

::: box connects Where this goes next
- The [evaluation](#/chapters/evaluation) chapter asks how anyone knows whether post-training made a model better.
- The [inference](#/chapters/inference) chapter explains why long reasoning is expensive to run.
- The [safety and governance](#/chapters/safety-governance) chapter returns to whose preferences a model is tuned to.
:::

## What ages fastest

Post-training methods change faster than any other part of the pipeline, and labs disclose less about them than about pre-training {as of 2026-12}. The methods here are the ones with published, primary descriptions. Treat any specific recipe as a snapshot.
