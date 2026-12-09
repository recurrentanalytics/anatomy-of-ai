---
id: evaluation
title: Evaluation
number: 8
part: model
asOf: 2026-12
summary: How anyone knows whether one model is better than another. Benchmarks and what they measure, the statistics of a score, contamination, human preference rankings, and why the hardest part is deciding what to measure.
---

Every chapter so far has assumed we can tell when a model gets better. Loss falls, but loss is not what anyone wants. People want a model that answers correctly, writes working code, and does not make things up. Measuring that is harder than it sounds, and many confident claims about which model leads rest on less evidence than they appear to.

This chapter covers the main ways models are evaluated, and the questions to ask of any score.

## Benchmarks

A [[benchmark]] is a fixed set of tasks with a scoring rule. Run the model on every task, score each answer, and report the average. Benchmarks are cheap, repeatable, and comparable across models, which is why they dominate reporting.

Three examples show the range:

- **MMLU** has multiple-choice questions on 57 subjects, from elementary mathematics to law [@hendrycks2021-mmlu]. Its test set has 14,079 questions [@hendrycks2021-mmlu]. When it was published, models up to 13 billion parameters scored near the 25% of random guessing, and GPT-3 reached 43.9% [@hendrycks2021-mmlu].
- **GSM8K** has 8,500 grade-school maths word problems written by people, each needing 2 to 8 steps, with 1,000 held out for testing [@cobbe2021-gsm8k]. The answer is a number, so scoring is automatic.
- **HumanEval** has 164 hand-written programming problems, each with unit tests [@chen2021-codex]. A program is correct if it passes the tests, which checks function, not resemblance to a reference answer.

Each benchmark trades realism for ease of scoring. Multiple choice is easy to score and unlike most real use. Unit tests check that code runs, not that it is readable or secure. A number at the end of a maths problem says nothing about whether the reasoning was sound.

### Scoring code: pass@k

Code can be checked by running it, so a model can be allowed several attempts. [[pass-at-k|pass@k]] is the chance that at least one of $k$ attempts passes [@chen2021-codex]. With 100 samples per problem, the original Codex model solved 70.2% of HumanEval, against 28.8% with one [@chen2021-codex].

::: box calc pass@k without the noise
Estimating pass@k by drawing exactly $k$ samples is noisy. Chen and colleagues instead draw $n \geq k$ samples, count the $c$ that pass, and compute the chance that a random $k$ of them include at least one pass: $1 - \binom{n-c}{k} / \binom{n}{k}$ [@chen2021-codex]. They used $n = 200$ [@chen2021-codex].

Suppose 10 of 200 samples pass [@assume]. Then pass@1 is $10 / 200 = 5\%$ [@derived]. pass@10 is $1 - \binom{190}{10} / \binom{200}{10} \approx 41\%$ [@derived]. pass@100 is over 99.9% [@derived].

The same model looks very different depending on $k$. A pass@100 score describes a system that can test its own answers; a pass@1 score describes what a user gets on the first try.
:::

## A score is a measurement, with error

A benchmark is a sample of questions from a much larger space of possible questions. A different sample would give a different score. The size of that wobble is the [[standard-error|standard error]], and for a right-or-wrong score it is $\sqrt{p(1-p)/n}$ for accuracy $p$ on $n$ questions [@miller2024-errorbars].

::: box calc How big is the wobble?
On a test of 164 questions, like HumanEval [@chen2021-codex], a model with true accuracy 50% has a standard error of $\sqrt{0.25 / 164} \approx 0.039$ [@derived]. A 95% interval is about $\pm 1.96 \times 3.9 \approx \pm 7.7$ percentage points [@derived]. Two models scoring 48% and 54% on it may not differ at all [@derived].

On MMLU's 14,079 test questions [@hendrycks2021-mmlu], a model at 80% has a 95% interval of about $\pm 1.96 \times \sqrt{0.16 / 14{,}079} \approx \pm 0.66$ points [@derived]. Large benchmarks measure finely; small ones do not.
:::

{{explorer evalnoise}}

{{explorer evalnoise preset="thousand"}}

Miller's recommendations for reporting evaluations start here: report standard errors; widen them when questions come in related groups, such as several questions about one passage; and when comparing two models on the same questions, analyse the question-by-question differences [@miller2024-errorbars]. Pairing helps because two models tend to find the same questions hard, so much of the noise is shared and cancels.

{{explorer evalnoise preset="paired"}}

::: box confusion A higher score is not always a better model
**The wrong idea:** if model B scores higher than model A on a benchmark, B is better at that task.

**What is actually going on:** the scores are estimates with error. On small benchmarks, differences of several points can be noise, as the explorer shows. And many reported comparisons are not like for like: different prompts, different numbers of examples in the prompt, different answer extraction, different sampling settings. A difference is only meaningful if it is larger than the error bars and the conditions were the same. Leaderboards that rank models without error bars invite over-reading.
:::

## Contamination

A benchmark only measures ability if the model has not seen the answers. Training sets scraped from the web can contain published benchmark questions, often with their solutions. This is [[contamination]], introduced in the data chapter.

It is hard to rule out. The GPT-3 authors searched their training data for overlaps with the benchmarks they reported, but a bug meant some were missed, and retraining was too expensive [@brown2020-gpt3]. HumanEval's problems were written by hand rather than copied from existing sources, which reduces the risk without eliminating it [@chen2021-codex]. Once a benchmark is published and widely discussed, its questions and answers spread across the web, and every later training crawl may include them.

Defences include held-out test sets kept private, benchmarks built from material newer than the model's training data, and checking whether a model performs suspiciously better on old questions than on comparable new ones. None is perfect.

::: deeper engineer
**Prompt sensitivity.** The same model's score can change with the wording of the instructions, the number of worked examples in the prompt, the order of multiple-choice options, and how the answer is extracted from free text. When papers report results "few-shot", the examples chosen matter. Reproducing a published number often requires the exact evaluation code.

**Variance reduction.** For questions with a free-form answer, sampling several answers per question and averaging reduces the noise from the model's own randomness. For multiple choice, reading the model's probability for each option, instead of one sampled answer, gives a less noisy score [@miller2024-errorbars].

**Clustered errors.** If a benchmark has ten questions about each of a hundred passages, it has closer to a hundred independent units than a thousand. Treating the thousand as independent understates the error bars [@miller2024-errorbars].

**Power.** Before running an expensive comparison, work out how many questions are needed to detect the difference you care about. If two models are expected to differ by one point, a benchmark of a few hundred questions cannot show it, however it comes out [@derived].
:::

## Asking people

For open-ended tasks, such as writing, explaining or advising, there is no answer key. The direct approach is to ask people which response they prefer.

Chatbot Arena does this at scale. A user asks a question, receives answers from two anonymous models, and votes for the better one [@chiang2024-arena]. The votes are combined into a ranking with the Bradley-Terry model, the same model of pairwise preference used to train reward models in the post-training chapter [@chiang2024-arena]. By early 2024 it had collected over 240,000 votes from about 90,000 users [@chiang2024-arena].

::: box calc How many votes does a ranking rest on?
The Arena paper reports about 8,000 votes per model on average [@chiang2024-arena]. If a model wins 52% of its votes, the standard error of that win rate is about $\sqrt{0.52 \times 0.48 / 8{,}000} \approx 0.0056$ [@derived], so a 95% interval of about $\pm 1.1$ points [@derived].

That is enough to separate models whose win rates differ by a few points. It is not enough to separate models a point apart, which is why the Arena paper constructs confidence intervals for its rankings [@chiang2024-arena].
:::

Human preference has its own biases. Votes come from whoever uses the site, asking whatever they choose; in the Arena paper, 77% of conversations were in English [@chiang2024-arena]. People may prefer answers that are longer, more confident or better formatted, whether or not they are more correct. A preference ranking measures what users like, which is related to, but not the same as, what is true or useful.

::: box confusion Benchmarks do not measure intelligence
**The wrong idea:** a model's benchmark scores measure how intelligent it is, and a model that beats human experts on a test is smarter than they are.

**What is actually going on:** a benchmark measures performance on its particular questions under its particular conditions. MMLU's questions were collected from freely available sources online, including practice questions for exams such as the GRE [@hendrycks2021-mmlu], a format that models trained on the web have seen in abundance. High scores show real capability on that kind of task, but people with the same score may differ from the model in everything the test does not ask: working over days, noticing when a question is wrong, knowing what they do not know. Each benchmark is evidence about one slice of ability.
:::

## The life cycle of a benchmark

Benchmarks follow a pattern. A new one is published where models score low. Within a few years, scores rise towards the ceiling, partly from real progress and partly from training data that increasingly resembles the test. The benchmark stops distinguishing between models and a harder one replaces it. MMLU went from a test that most models could not beat by guessing [@hendrycks2021-mmlu] to one that frontier models score highly on {as of 2026-12}.

This is why the most informative evaluations of a model are often not the headline numbers but evaluations designed for a specific question, run carefully, with error bars, on tasks close to the intended use.

::: deeper code
Computing a score with a standard error, and a paired comparison, takes a few lines:

```python cite=miller2024-errorbars
import numpy as np

a = np.array(scores_model_a)       # 1 if correct, 0 if not, one entry per question
b = np.array(scores_model_b)       # same questions, same order

def mean_se(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))

print(mean_se(a), mean_se(b))
d = b - a                          # question-level differences
m, s = mean_se(d)
print(f"difference {m:.3f} +/- {1.96 * s:.3f}")
```

The paired standard error of `d` is usually smaller than combining the two separate standard errors, because the questions both models find hard cancel out.
:::

::: box history From loss to leaderboards
Early language models were compared by perplexity on held-out text, a direct measure of loss. As models became useful, evaluation moved to tasks: reading comprehension, then broad knowledge tests like MMLU in 2020 [@hendrycks2021-mmlu], maths like GSM8K in 2021 [@cobbe2021-gsm8k], and code with HumanEval in 2021 [@chen2021-codex]. Human-preference platforms like Chatbot Arena added a measure of what users like [@chiang2024-arena]. As models improve, evaluations increasingly test long, multi-step tasks closer to real work {as of 2026-12}.
:::

::: box why Why this matters
Claims that one model beats another move markets, guide purchasing and shape policy. Knowing what a benchmark measures, how noisy it is, and whether it could be contaminated is the difference between reading a score and being read by one.
:::

::: box connects Where this goes next
- Part II, starting with the [GPU](#/chapters/gpu), turns to the machines that train and run these models.
- The [safety and governance](#/chapters/safety-governance) chapter covers evaluations for dangerous capabilities.
- The [scaling laws](#/chapters/scaling-laws) chapter showed how Llama 3 forecast benchmark scores from loss.
:::

## What ages fastest

Specific benchmarks and leaderboards turn over every year or two {as of 2026-12}. Treat any particular score as a dated snapshot. The statistics of measurement and the problem of contamination do not age.
