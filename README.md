# Anatomy of AI

An interactive atlas of language models, GPUs and the systems around them. Static site
(Vite, TypeScript, Preact, hash router), installable and readable offline, deployed to
GitHub Pages by `.github/workflows/deploy.yml`.

## Commands

| Command | What it does |
|---|---|
| `npm run dev` | compile content, start the dev server |
| `npm run lint` | content lint only (citations, glossary links, presets, dashes, dates) |
| `npm run test:lint` | prove the lint catches every rule on a deliberately broken fixture |
| `npm run build` | lint self-test, content build, type check, production build |
| `npm run check` | browser check of every route: console errors, axe, offline reload (`-- --screens` saves screenshots to `checks/`) |

## Content

```
content/chapters/*.md   content/cases/*.md   content/deep-dives/*.md   content/pages/*.md
content/glossary.yaml   content/sources.yaml
src/explorers/registry.ts   explorer definitions and named presets (pure data)
```

Markdown extensions:

- `[@key]`, `[@a; @b]`, `[@key, p. 3]` cite sources; `[@derived]` marks a number calculated in the text; `[@assume]` an illustrative assumption.
- `[[term-id]]` or `[[term-id|shown text]]` link to the glossary.
- `{as of 2026-12}` dates a claim that will change.
- `::: box calc Title` ... `:::` boxes: why, steps, confusion, engineer, code, history, connects, calc.
- `::: deeper engineer` / `::: deeper code` ... `:::` text shown at the "+ Engineer" or "+ In code" depth.
- `{{explorer name preset="id"}}` on its own line embeds an explorer.
- `$...$` and `$$...$$` math (KaTeX, rendered at build time). Display math with numbers needs a `% [@key]` comment inside.
- Code blocks with numbers need `cite=key|derived|assume` in the info string, e.g. ` ```python cite=assume `.

The build fails if any sentence with a digit lacks a citation, anywhere: prose, headings, list
items, table rows, box titles, front matter, glossary definitions and explorer captions. Product
names containing digits (FP32, H100) are on a reviewed allowlist in `scripts/content/lint.ts`.
Cite before the full stop: `80 GB [@source].`

Source statuses: `checked` (read in the original; note names the section), `excerpt` (search
excerpts only), `corroborated` (note names the independent sources), `to-check`.
