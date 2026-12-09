---
id: about
title: How this atlas is made
summary: The rules every page follows, and how to tell how far to trust any sentence.
---

This atlas is a learning resource first. It aims to take a curious beginner to real understanding of language models and the machines that run them. Buzzword fluency is not the goal. Its rules exist so that you can always tell where a claim comes from and how far to trust it.

## Every number has a source

Any sentence that contains a number carries a marker. A small numbered link leads to a source. A marker reading **calc** means the number is worked out in the text, so you can redo it yourself. A marker reading **assumed** means the number is an illustrative assumption, chosen to make an example concrete, and not a measured fact.

A script checks this rule every time the atlas is built. It reads every paragraph, heading, list item, table row, caption and box title. If it finds a number without a marker, the build fails and nothing is published.

## Sources say how well they were checked

Each source carries one of four labels.

- **Checked** means the source was read in the original, and its entry says which section or page supports the claim.
- **Corroborated** means the claim was confirmed by independent sources, and the entry says which ones and how.
- **Excerpt** means only a summary, abstract or excerpt of the source was read, not the full original. The entry says which part.
- **To check** means the source has not been verified yet.

A label is never upgraded without the work behind it. If a claim cannot be supported, the claim or its number is removed.

## Primary sources first

The atlas prefers papers, technical reports, model cards, vendor datasheets and official documentation. Vendor numbers are marked as vendor marketing when they are, and the text says whether a figure is a peak, a sparse figure or a best case. The gap between peak and achieved performance gets its own explanation in the chapter on GPUs.

## Dates on everything that moves

Models, prices, chips and market shares change quickly. Claims about them carry an **as of** date, and each chapter says when its fast-moving claims were last checked. Treat anything dated as a snapshot.

## Three depths

The main text assumes no background beyond arithmetic. Switch on **+ Engineer** to see formulas, derivations and hardware detail. Switch on **+ In code** to see what the idea looks like in PyTorch or in a model configuration, and what that code hides. You can also open a single deeper section without switching the whole page.

## Simplifications are named

Explorers use small models and simple formulas so they can run in your browser. Each one says what it leaves out.
