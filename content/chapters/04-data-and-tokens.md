---
id: data-and-tokens
title: Data and tokens
number: 4
part: model
asOf: 2026-12
summary: What a language model is trained on and how text becomes the numbers it reads. Where the data comes from, how it is cleaned and mixed, and how a tokenizer is built from scratch.
---

A language model learns only from its training data. Everything it can do, from grammar to arithmetic to the names of rivers, it absorbed from text it was shown. So two questions sit underneath every model: what text, and in what form?

This chapter answers both. The first half follows data from the raw web to a training set. The second half builds a [[tokenizer]], the piece that turns text into the numbers a model actually reads.

## How much text

The numbers are hard to picture. Llama 3 405B was trained on 15.6 trillion [[token|tokens]] [@llama3-2024]. GPT-3, four years earlier, was trained on 300 billion [@brown2020-gpt3].

::: box calc How much reading is fifteen trillion tokens?
On English text, the Llama 3 tokenizer averages 3.94 characters per token [@llama3-2024]. Treating the whole training set as if it compressed like English, 15.6 trillion tokens is about $15.6 \times 10^{12} \times 3.94 \approx 6.1 \times 10^{13}$ characters [@derived].

A long novel has perhaps half a million characters [@assume]. The training set is then on the order of $6.1 \times 10^{13} / 5 \times 10^{5} \approx 1.2 \times 10^{8}$ novels, about a hundred million books [@derived]. No person could read that in thousands of lifetimes.

The set is not all English, and code and other languages compress differently, so treat this as an order of magnitude, nothing more.
:::

## Where the text comes from

Most pre-training text comes from the public web, usually through crawls of web pages. GPT-3's main source was Common Crawl, a public archive of web crawls: 41 monthly snapshots from 2016 to 2019, which came to 45 TB of compressed text before filtering and 570 GB after [@brown2020-gpt3]. The ratio is the story. Most of the raw web is not worth training on.

Other sources are added for quality or for skills the web underrepresents: books, encyclopaedias, code, scientific papers, mathematics. Labs disclose their sources unevenly, and some disclose very little {as of 2026-12}. The Llama 3 paper describes its pipeline in detail but does not list every source by name [@llama3-2024].

### Cleaning

Raw web pages are mostly not prose. They are menus, cookie notices, adverts, repeated templates, spam and machine-generated pages. The Llama 3 team describes the steps they applied [@llama3-2024]:

1. **Extraction.** Pull the main text out of the HTML, keeping the structure of maths and code.
2. **Safety and privacy filters.** Drop sites likely to hold unsafe content or large amounts of personal information.
3. **[[deduplication|De-duplication]]** at three levels: keep one copy of each URL, remove near-identical documents, and remove lines repeated too often, such as boilerplate.
4. **Heuristic filters.** Drop documents with too much repetition or too many unusual tokens.
5. **Model-based quality filters.** Train small classifiers to score how much a page resembles high-quality text, and keep the pages that score well.

Each step is a judgement about what "good" text means, and those judgements shape the model. A filter that prefers text resembling Wikipedia will favour a particular style, topic range and set of languages.

::: deeper engineer
**Near-duplicate detection at scale.** Comparing every pair of documents is impossible for billions of documents. MinHash makes it cheap. Break each document into overlapping word sequences, called shingles. Apply a random hash function to every shingle and keep the smallest value. The chance that two documents keep the same smallest value equals the fraction of shingles they share, their Jaccard similarity [@derived]. Repeat with many hash functions, group documents whose signatures agree in enough places, and only compare within groups. Llama 3 applied MinHash across its whole dataset [@llama3-2024].

**Line-level de-duplication.** Llama 3 removed any line that appeared more than 6 times within each bucket of 30 million documents [@llama3-2024]. The authors note this also removed some frequent high-quality text, but their evaluations still improved [@llama3-2024]. That is typical of data work: rules are blunt, and their value is measured by training models, not by inspecting the data.

**Language identification.** Llama 3 used a fast classifier to sort documents into 176 languages, then cleaned each language separately [@llama3-2024].
:::

### Mixing

A training set is not simply everything that survived cleaning. The [[data-mix|data mix]] sets how often each kind of text is sampled. Llama 3's final mix was roughly 50% general knowledge, 25% mathematics and reasoning, 17% code and 8% other languages [@llama3-2024]. The team chose it by training small models on candidate mixes and using scaling laws to predict which mix would do best at full size [@llama3-2024], the subject of a later chapter.

High-quality sources are often sampled more than their size alone would justify, so the model sees them several times. One full pass over a source is an [[epoch]].

::: box calc How many times did GPT-3 read Wikipedia?
GPT-3 was trained on 300 billion tokens [@brown2020-gpt3]. Wikipedia had 3 billion tokens and a 3% weight in the mix [@brown2020-gpt3].

Drawing 3% of 300 billion tokens from Wikipedia gives $0.03 \times 300 \times 10^9 = 9 \times 10^9$ tokens, three passes over its 3 billion [@derived]. The paper reports 3.4 passes [@brown2020-gpt3]; the gap comes from rounding in the published weights and sizes [@derived].

Common Crawl, with 410 billion tokens and a 60% weight, was not even read once: 0.44 of an epoch [@brown2020-gpt3]. The best text was read several times; most of the web was read less than once.
:::

::: box confusion A model does not store its training data
**The wrong idea:** a language model is a compressed copy of the internet that looks things up when asked.

**What is actually going on:** Llama 3 8B has 8 billion parameters [@llama3-2024], which at two bytes each is 16 GB [@derived], while its training text ran to tens of trillions of characters by the calculation above. The parameters cannot hold the text. Training adjusts them to predict text well, which means capturing patterns: grammar, facts that recur often, styles of reasoning. Models do memorise some passages, especially ones repeated many times in the data, which is one reason de-duplication matters. But recall is reconstruction from patterns, not retrieval, which is why it can be confidently wrong.
:::

### The date in the data

Training data has an end. Llama 3's data contains knowledge until the end of 2023 [@llama3-2024]. Ask a model about events after its data ends and it cannot know them, unless it is given search or documents at the time it answers. This is the reason the atlas dates things: a model's knowledge has an "as of" date too.

### Contamination

If a benchmark's test questions appear in the training data, a high score may only show that the model has seen the answers. This is [[contamination]]. The GPT-3 authors tried to remove overlaps with the benchmarks they tested, but a bug left some in [@brown2020-gpt3]. The Llama 3 team left the training sets of common benchmarks out of the high-quality data used at the end of training, so that benchmark scores would stay meaningful [@llama3-2024]. On a web-scale dataset, perfect removal is very hard, and the chapter on evaluation returns to what this means for published scores.

## Tokens: what the model actually reads

A model does not read characters or words. It reads tokens: pieces of text from a fixed [[vocabulary]], each with an integer id. The tokenizer converts text to ids before the model sees it and converts ids back to text afterwards.

Why not use characters? Because sequences would be long. Attention, as the transformer chapter shows, grows more expensive with sequence length, so a model reading single characters would spend far more compute on the same text. Why not use whole words? Because there are too many: every name, typo, number and word in every language would need its own entry, and any word not in the list could not be read at all.

Subword tokens sit between the two. Common words become single tokens. Rare words split into a few familiar pieces. Any text can still be written down, letter by letter if necessary.

### Byte pair encoding

The standard way to build a subword vocabulary is [[bpe|byte pair encoding]], adapted for language by Sennrich and colleagues [@sennrich2016-bpe]. The algorithm is short:

1. Start with a vocabulary of single characters.
2. Count every pair of adjacent symbols in the training text.
3. Merge the most frequent pair into a new symbol, and add it to the vocabulary.
4. Repeat until the vocabulary is the size you want.

The final vocabulary is the starting characters plus one entry per merge, and the number of merges is the only setting [@sennrich2016-bpe]. The tokenizer below learns from a few paragraphs of English. Drag the slider from zero and watch the most common pairs fuse first.

{{explorer tokenizer}}

{{explorer tokenizer preset="characters"}}

To split new text, the tokenizer replays its merges in the order it learned them. Text that resembles the training text compresses well. Text that does not stays in small pieces.

{{explorer tokenizer preset="german"}}

::: box calc What a better tokenizer buys
Moving from the Llama 2 tokenizer to the Llama 3 tokenizer raised English compression from 3.17 to 3.94 characters per token [@llama3-2024].

The same English text now needs $3.17 / 3.94 \approx 0.80$ as many tokens, about 20% fewer [@derived]. Since training and inference cost scale with the number of tokens, that is about 20% less compute per page of English, and about 25% more text in the same context window, because $3.94 / 3.17 \approx 1.24$ [@derived].

The price is a larger vocabulary. Llama 3 uses 128,000 tokens [@llama3-2024], and with a vector of 4,096 numbers per token, its input embedding table alone holds $128{,}000 \times 4{,}096 \approx 524$ million parameters in the 8B model [@derived].
:::

::: box confusion A token is not a word
**The wrong idea:** a token is roughly a word, so counting tokens is counting words.

**What is actually going on:** a token is whatever piece the tokenizer learned. In English, OpenAI's rule of thumb is about four characters, or three quarters of a word, per token [@openai-tokens-help]. But the ratio depends on the language, the subject and the tokenizer. Languages that were rare in the tokenizer's training text split into more tokens, so the same message costs more to process, takes more of the context window, and, when priced per token, costs more money.
:::

::: box confusion The model does not see letters
**The wrong idea:** a language model reads text the way you do, so it can always count the letters in a word.

**What is actually going on:** the model receives token ids. A common word arrives as a single id with no letters inside it at all. The model can only learn which letters a token contains from patterns in its training data. This is why models can be oddly bad at spelling backwards or counting letters while doing much harder things well. Numbers are a similar case: how a tokenizer splits digits affects how easily a model learns arithmetic.
:::

{{explorer tokenizer preset="numbers"}}

::: deeper engineer
**Bytes, not characters.** The tokenizer in the explorer starts from characters, so a character it never saw becomes an unknown single token. Production tokenizers start from the bytes of the text, in the standard UTF-8 encoding, instead. There are only $2^8 = 256$ possible bytes [@derived], so any text in any script can be encoded, with merges making common sequences cheap. Characters outside basic ASCII take two to four bytes each in UTF-8, so text in those scripts starts from more symbols and relies more on merges.

**Pre-splitting.** Before merging, text is split into chunks, for example a word with its leading space, so that merges never cross a word boundary [@sennrich2016-bpe]. The explorer does the same. The exact splitting rules, especially for digits, punctuation and whitespace, differ between tokenizers and matter for code and arithmetic.

**Special tokens.** Vocabularies also hold tokens that never appear in text: markers for the start and end of a document, and in chat models, markers for who is speaking. The post-training chapter shows how these turn a text predictor into an assistant.

**Llama 3's vocabulary** combines 100,000 tokens from OpenAI's tiktoken tokenizer with 28,000 added for languages other than English, which improved compression in those languages without affecting English [@llama3-2024].
:::

::: deeper code
A complete byte pair encoding trainer, in the style of the one in the original paper [@sennrich2016-bpe]:

```python cite=sennrich2016-bpe
from collections import Counter

def train_bpe(words: Counter, merges: int):
    # words maps a word, split into symbols, to its count
    vocab = {tuple(w): c for w, c in words.items()}
    learned = []
    for _ in range(merges):
        pairs = Counter()
        for sym, c in vocab.items():
            for a, b in zip(sym, sym[1:]):
                pairs[a, b] += c
        if not pairs:
            break
        a, b = max(pairs, key=pairs.get)       # the most frequent pair
        learned.append((a, b))
        new = {}
        for sym, c in vocab.items():           # merge it everywhere
            out, i = [], 0
            while i < len(sym):
                if i + 1 < len(sym) and (sym[i], sym[i + 1]) == (a, b):
                    out.append(a + b); i += 2
                else:
                    out.append(sym[i]); i += 1
            new[tuple(out)] = c
        vocab = new
    return learned
```

The real thing differs in scale, not idea: production trainers work on bytes, process billions of words, and update pair counts incrementally instead of recounting after every merge.
:::

::: box history Compression, then translation, then everything
Byte pair encoding began in 1994 as a data compression method by Philip Gage, replacing the most frequent pair of bytes with an unused byte [@sennrich2016-bpe]. Sennrich, Haddow and Birch adapted it in 2016 to let translation systems handle rare words by splitting them into subword units [@sennrich2016-bpe]. Variants working on bytes rather than characters are now widely used to tokenize text for large language models {as of 2026-12}.
:::

::: box why Why this matters
Data and tokenization are the least glamorous parts of a language model and among the most consequential. They decide what the model can know, what it is good at, which languages it serves well, and what it costs to use in each language. When two models with the same architecture behave differently, the data is usually the first place to look.
:::

::: box connects Where this goes next
- The [transformer](#/chapters/transformer) chapter takes the token ids and turns them into vectors.
- The [scaling laws](#/chapters/scaling-laws) chapter asks how many tokens a model of a given size should see.
- The [evaluation](#/chapters/evaluation) chapter returns to contamination.
:::

## What ages fastest

Dataset sizes grow every year, and the recipes for filtering and mixing are among the most closely guarded parts of model development {as of 2026-12}. The steps described here come from papers that published them, which makes them representative of the methods but not necessarily of what labs do today {as of 2026-12}.
