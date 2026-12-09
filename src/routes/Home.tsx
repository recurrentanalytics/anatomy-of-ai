import { index } from '../content.ts';
import { parts } from '../outline.ts';

export function Home() {
  const written = new Map(index.pages.filter((p) => p.kind === 'chapter').map((p) => [p.id, p]));
  const story = index.pages.some((p) => p.kind === 'page' && p.id === 'story');
  return (
    <div class="page home">
      <header class="page-head">
        <p class="eyebrow">An atlas</p>
        <h1 tabindex={-1}>Anatomy of AI</h1>
        <p class="lede">
          Language models, the chips they run on, and the buildings, power lines and supply chains around them.
          Written to take a curious beginner to real understanding, one idea at a time.
        </p>
      </header>
      <section class="start" aria-labelledby="how-title">
        <h2 id="how-title">How to read it</h2>
        <ul class="plain">
          <li>{story ? <a href="#/story">The whole story</a> : <span>The whole story (planned)</span>} tells the entire subject in one pass. Read it first and again at the end.</li>
          <li>Every chapter has a main text. Switch on <strong>+ Engineer</strong> for formulas and hardware detail, and <strong>+ In code</strong> for what it looks like in PyTorch or a model config.</li>
          <li>Underlined terms open a short definition. Small numbers lead to sources, each marked by how carefully it was checked.</li>
        </ul>
      </section>
      {parts.map((part) => (
        <section class="part" aria-labelledby={`part-${part.id}`}>
          <h2 id={`part-${part.id}`}>{part.title}</h2>
          <p class="muted">{part.blurb}</p>
          <ol class="chapter-list">
            {part.chapters.map((c) => {
              const w = written.get(c.id);
              return (
                <li class={w ? 'written' : 'planned'}>
                  <a href={`#/chapters/${c.id}`}>
                    <span class="chapter-title">{c.title}</span>
                    <span class="chapter-blurb">{c.blurb}</span>
                    {!w && <span class="tag">planned</span>}
                  </a>
                </li>
              );
            })}
          </ol>
        </section>
      ))}
      <section class="part" aria-labelledby="more-title">
        <h2 id="more-title">Beyond the chapters</h2>
        <ul class="tiles">
          <li><a href="#/cases"><strong>Case studies</strong><span>Real events, each with a timeline, a calculation and the wrong lessons people drew.</span></a></li>
          <li><a href="#/deep"><strong>Hard ideas, slowly</strong><span>Long texts on the ideas people half-understand for years.</span></a></li>
          <li><a href="#/map"><strong>A geography of compute</strong><span>Where chips are made, where datacentres stand, where the power comes from.</span></a></li>
          <li><a href="#/glossary"><strong>Glossary</strong><span>Short definitions, linked from the text.</span></a></li>
          <li><a href="#/sources"><strong>Sources</strong><span>Everything cited, with how well each was checked.</span></a></li>
        </ul>
      </section>
    </div>
  );
}
